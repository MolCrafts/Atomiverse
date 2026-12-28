"""Periodic argon RPMD. Set ORACLE to a Python with OpenMM if separate."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

for key in ("OPENMM_CPU_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "16"

import numpy as np

root = Path(__file__).resolve().parents[3] / "regressions/path/rpmd"
sys.path.insert(0, str(root))
deck = json.loads((root / "periodic.json").read_text())
n, beads, steps = 2048, 32, 10
sigma, epsilon, cutoff = (deck[k] for k in ("sigma", "epsilon", "cutoff"))
mass = np.full(n, deck["mass"][0])
length = sigma * (n / 0.8) ** (1 / 3)
temperature = 120.0
dt = 0.001


def copies(q, v):
    rng = np.random.default_rng(815)
    for _ in range(beads):
        yield q + rng.normal(0, 0.001, q.shape), v + rng.normal(0, 0.05, v.shape)


def oracle():
    import openmm as mm

    platform = mm.Platform.getPlatformByName("CPU")
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*(np.eye(3) * length))
    lj = mm.NonbondedForce()
    lj.setNonbondedMethod(lj.CutoffPeriodic)
    lj.setCutoffDistance(cutoff)
    lj.setUseDispersionCorrection(False)
    for m in mass:
        system.addParticle(m)
        lj.addParticle(0, sigma, epsilon)
    system.addForce(lj)

    # Melt an FCC seed once, then share the actual snapshot over the pipe.
    heat = mm.LangevinMiddleIntegrator(temperature, 5.0, 0.004)
    heat.setRandomNumberSeed(41)
    ctx = mm.Context(system, heat, platform)
    cells = np.indices((8, 8, 8)).reshape(3, -1).T
    basis = 0.5 * np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    ctx.setPositions((cells[:, None] + basis).reshape(n, 3) * length / 8)
    ctx.setVelocitiesToTemperature(temperature, 37)
    heat.step(3000)
    state = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=True)
    q = state.getPositions(asNumpy=True)._value
    v = state.getVelocities(asNumpy=True)._value
    del ctx, heat
    print(mm.__version__, flush=True)
    for field in (q, v):
        sys.stdout.buffer.write(np.asarray(field, dtype=np.float64).tobytes())
    sys.stdout.buffer.flush()
    ring = mm.RPMDIntegrator(beads, temperature, 1.0, dt)
    ring.setApplyThermostat(False)
    _ctx = mm.Context(system, ring, platform)
    for i, (x, u) in enumerate(copies(q, v)):
        ring.setPositions(i, x)
        ring.setVelocities(i, u)
    ring.step(2)
    print("ready", flush=True)
    for _ in sys.stdin:
        start = time.perf_counter()
        ring.step(steps)
        print(time.perf_counter() - start, flush=True)


def compare():
    import molpy
    from atomiverse import PairLJCut
    from atomiverse.path import Pimd
    from check_rpmd import frame

    command = [os.environ.get("ORACLE", sys.executable), __file__, "oracle"]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        version = proc.stdout.readline().decode().strip()
        q, v = (
            np.frombuffer(proc.stdout.read(n * 24), dtype=np.float64).reshape(n, 3)
            for _ in range(2)
        )
        initial = []
        for x, u in copies(q, v):
            bead = frame(x, u, mass, False)
            bead.box = molpy.Box.ortho([length] * 3)
            initial.append(bead)
        centroid = initial[0].copy()
        reduced = (
            deck["omega_per_bead_ps"]
            * temperature
            / (2 * np.pi * deck["temperature_K"])
        )
        ring = Pimd(beads, reduced, dt, steps_per_block=1, units="lj", mode="rpmd")
        ring.set_evaluator(PairLJCut(epsilon, sigma, cutoff, energy_shift=False))
        ring.initialize(initial)
        ring.run(centroid, 2)
        if proc.stdout.readline() != b"ready\n":
            raise RuntimeError("OpenMM warmup failed")
        print(
            json.dumps(
                dict(
                    openmm=version,
                    platform="CPU",
                    atoms=n,
                    beads=beads,
                    steps=steps,
                    warmup=2,
                    threads=16,
                    dt_ps=dt,
                    temperature_K=temperature,
                    temperature_lj=reduced,
                    mass_Da=mass[0],
                    cutoff_nm=cutoff,
                    length_nm=length,
                    thermostat=False,
                    load=os.getloadavg(),
                )
            ),
            flush=True,
        )
        times = []
        for i in range(5):
            start = time.perf_counter()
            ring.run(centroid, steps)
            cpu = time.perf_counter() - start
            proc.stdin.write(b"step\n")
            proc.stdin.flush()
            ref = float(proc.stdout.readline())
            times.append((cpu, ref))
            print(json.dumps(dict(run=i, cpu_s=cpu, openmm_s=ref)), flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("OpenMM timing failed")
        cpu, ref = np.min(times, axis=0)
        print(json.dumps(dict(cpu_s=cpu, openmm_s=ref, load=os.getloadavg())))


if __name__ == "__main__":
    if sys.argv[1:] == ["oracle"]:
        oracle()
    else:
        compare()
