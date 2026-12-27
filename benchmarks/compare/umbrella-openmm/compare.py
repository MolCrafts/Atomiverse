"""One-thread periodic umbrella comparison. Run with OMP_NUM_THREADS=1."""

import json
import os
from time import perf_counter

import molpy
import numpy as np
import openmm as mm
from openmm import unit

import atomiverse as av

DT = 0.00025  # ps
MASS = 12.0
K = 2.5
KJ_MOL_PER_EV = 96.48533212331002
SIDE = 6
BOX = SIDE * 5.0
STEPS = 1000
ORIGINS = np.indices((SIDE,) * 3).reshape(3, -1).T * 5.0
XYZ = (ORIGINS[:, None, :] + [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 0, 1]]).reshape(
    -1, 3
)
TAGS = np.arange(1, len(XYZ) + 1, dtype=np.int32)
CENTERS = (1.1, 1.4, 1.2)


def frame_for(order):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(BOX)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", TAGS[order].copy())
    atoms.insert("mass", np.full(len(TAGS), MASS))
    atoms.insert("type_id", np.zeros(len(TAGS), dtype=np.uint64))
    atoms.insert("atomic_number", np.full(len(TAGS), 6, dtype=np.uint64))
    for axis, values in zip("xyz", XYZ[order].T):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    return frame


def cpu():
    start = perf_counter()
    md = av.MD(device="cpu", units="metal")
    md.set_integrator(av.VelocityVerlet(DT))
    md.enable_profiling("off")
    for tags in TAGS.reshape(-1, 4).tolist():
        for n, cv in enumerate((av.DistanceCV, av.AngleCV, av.DihedralCV), 2):
            md.set_evaluator(av.HarmonicBias(cv(*tags[:n]), K, CENTERS[n - 2]))
    md.build()
    setup = perf_counter() - start
    times = []
    for steps, stride in [(0, 1), (0, -1), (STEPS, 1)]:
        frame = frame_for(slice(None, None, stride))
        start = perf_counter()
        md.run(frame, steps)
        times.append(perf_counter() - start)
        if stride == 1 and not steps:
            initial = frame.meta["energy"]
    return [setup, *times], initial, frame.meta["energy"]


def reference():
    start = perf_counter()
    system = mm.System()
    for _ in TAGS:
        system.addParticle(MASS)
    system.setDefaultPeriodicBoxVectors(*(np.eye(3) * BOX * unit.angstrom))
    for n, kind in enumerate(("Bond", "Angle", "Torsion"), 2):
        coord = "r" if n == 2 else "theta"
        scale = 10 if n == 2 else 1
        force = getattr(mm, f"Custom{kind}Force")(f"0.5*k*({coord}-x0)^2")
        force.setUsesPeriodicBoundaryConditions(True)
        for name in ("k", "x0"):
            getattr(force, f"addPer{kind}Parameter")(name)
        params = [K * KJ_MOL_PER_EV * scale**2, CENTERS[n - 2] / scale]
        add = getattr(force, f"add{kind}")
        for i in range(0, len(TAGS), 4):
            add(*range(i, i + n), params)
        system.addForce(force)
    integrator = mm.VerletIntegrator(DT)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(XYZ * unit.angstrom)
    setup = perf_counter() - start
    start = perf_counter()
    state = context.getState(getEnergy=True, getForces=True)
    single = perf_counter() - start
    initial = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    # OpenMM's leapfrog stores v(-dt/2). Match zero full-step velocities.
    f = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    context.setVelocities(-0.5 * DT * f / MASS)
    start = perf_counter()
    integrator.step(STEPS)
    state = context.getState(
        getEnergy=True, getForces=True, getPositions=True, getVelocities=True
    )
    elapsed = perf_counter() - start
    final = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    return (
        [setup, single, None, elapsed],
        initial / KJ_MOL_PER_EV,
        final / KJ_MOL_PER_EV,
    )


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("Set OMP_NUM_THREADS=1 to match OpenMM Reference")
    settings = dict(
        atomiverse=av.__version__,
        revision=av.__git_commit__,
        openmm=mm.version.full_version,
        platform="Reference",
        atoms=len(TAGS),
        windows=3 * len(ORIGINS),
        threads=1,
        dt_ps=DT,
        steps=STEPS,
        evaluations=STEPS + 1,
        load_before=os.getloadavg(),
    )
    samples = []
    for trial in range(6):
        a, initial, final = cpu()
        b, initial_ref, final_ref = reference()
        np.testing.assert_allclose(initial, initial_ref, rtol=1e-9, atol=0)
        print(
            json.dumps(
                dict(
                    **settings,
                    trial=trial,
                    cpu_s=a,
                    reference_s=b,
                    initial_eV=[initial, initial_ref],
                    final_eV=[final, final_ref],
                )
            ),
            flush=True,
        )
        if trial:
            samples.append((a[-1], b[-1]))
    best, oracle = np.min(samples, axis=0)
    print(
        json.dumps(
            dict(**settings, load_after=os.getloadavg(), t_s=best, t_oracle_s=oracle)
        )
    )
