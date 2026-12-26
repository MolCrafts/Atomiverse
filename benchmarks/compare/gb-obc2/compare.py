"""Time alternating single points. Run with OMP_NUM_THREADS set for both engines."""

import json
import os
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
import openmm as mm
from atomiverse.units import from_style

threads = os.environ["OMP_NUM_THREADS"]
side = 37
n = side**3
i = np.arange(n)
kind = i % 2
q = np.where(kind, 0.4, -0.4)
xyz = 1.0 + 3 * np.column_stack((i % side, i // side % side, i // side**2))
xyz[:, 0] += 0.03 * (i % 5)
radii, scales = [1.5, 1.7], [0.8, 0.9]
pin = (
    Path(__file__).resolve().parents[3] / "regressions/multiscale/gb_obc2/openmm.jsonl"
)
with pin.open() as stream:
    k = json.loads(next(stream))["K"]
factor = from_style("real").coulomb_constant * 0.4184 * (1 / 78.3 - 1) / k

start = perf_counter()
frame = molpy.Frame()
frame.box = molpy.Box.cube(3 * side)
frame.meta["units_style"] = "real"
atoms = molpy.Block()
atoms.insert("type_id", kind.astype(np.uint64))
atoms.insert("tag", i.astype(np.int32))
atoms.insert("charge", q)
for key, col in zip("xyz", xyz.T):
    atoms.insert(key, col.copy())
frame["atoms"] = atoms
gb = av.GbObc2(radii, scales, av.GbObc2.Mode.CutoffPeriodic, 10, factor, 78.3 * factor)
driver = (
    av.Evaluate(units="real").set_neighbor(av.NeighborList(10, 0.5)).set_evaluator(gb)
)
driver.build()
cpu_setup = perf_counter() - start

start = perf_counter()
system = mm.System()
system.setDefaultPeriodicBoxVectors(*(np.eye(3) * 0.3 * side))
force = mm.GBSAOBCForce()
force.setNonbondedMethod(force.CutoffPeriodic)
force.setCutoffDistance(1.0)
force.setSolventDielectric(78.3)
force.setSoluteDielectric(1.0)
force.setSurfaceAreaEnergy(2.25936)
for charge, t in zip(q, kind):
    system.addParticle(12)
    force.addParticle(charge, radii[t] / 10, scales[t])
system.addForce(force)
context = mm.Context(
    system,
    mm.VerletIntegrator(0.001),
    mm.Platform.getPlatformByName("CPU"),
    {"Threads": threads},
)
print(
    json.dumps(
        {
            "atoms": n,
            "threads": int(threads),
            "atomiverse": av.__version__,
            "openmm": mm.version.full_version,
            "cpu_setup_s": cpu_setup,
            "oracle_setup_s": perf_counter() - start,
            "iterations": 1,
            "load_before": os.getloadavg(),
        }
    ),
    flush=True,
)

samples = []
for step in range(6):
    # Move the two species in opposite directions, below half the skin.
    xyz[:, 0] += 0.0037 * (2 * kind - 1)
    # Evaluate can sort rows. Supply the input type and coordinate by tag.
    tags = np.asarray(frame["atoms"]["tag"])
    frame["atoms"].insert("type_id", kind[tags].astype(np.uint64))
    frame["atoms"].insert("x", xyz[tags, 0])
    start = perf_counter()
    driver.run(frame)
    energy = frame.meta["energy"] * 4.184
    forces = (
        np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]) * 41.84
    )
    cpu = perf_counter() - start

    context.setPositions(xyz / 10)
    start = perf_counter()
    state = context.getState(getEnergy=True, getForces=True)
    reference = state.getPotentialEnergy().value_in_unit(mm.unit.kilojoules_per_mole)
    ref_forces = state.getForces(asNumpy=True).value_in_unit(
        mm.unit.kilojoules_per_mole / mm.unit.nanometer
    )
    oracle = perf_counter() - start
    delta = forces - ref_forces[np.asarray(frame["atoms"]["tag"])]
    print(
        json.dumps(
            {
                "step": step,
                "warmup": step == 0,
                "t_s": cpu,
                "t_oracle_s": oracle,
                "energy": energy,
                "oracle_energy": reference,
                "max_force_difference": float(np.max(np.abs(delta))),
            },
            allow_nan=False,
        ),
        flush=True,
    )
    if step:
        samples.append((cpu, oracle))

print(
    json.dumps(
        {
            "t_s": min(x for x, y in samples),
            "t_oracle_s": min(y for x, y in samples),
            "load_after": os.getloadavg(),
        }
    )
)
