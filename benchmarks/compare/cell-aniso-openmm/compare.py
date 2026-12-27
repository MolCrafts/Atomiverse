"""Time diagonal cell updates against periodic OpenMM CPU harmonic bonds."""

import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
import openmm as mm
from atomiverse.potentials.bond import Harmonic
from openmm import unit

threads = int(os.environ["OMP_NUM_THREADS"])
conversion = 96.48533212331002
pressure_scale = 1602176.634
target = pressure_scale / 4096
gain, cap, stol = 12, 0.05, 1e-12
steps = 8
length = 256.0
centers = (np.indices((32, 32, 24)).reshape(3, -1).T + 0.5) * (
    length / np.array([32, 32, 24])
)
n = len(centers)
kinds = np.arange(n, dtype=np.uint32) % 3
offset = np.eye(3)[kinds]
xyz = np.vstack((centers - offset, centers + offset))
rest = [2.25, 1.75, 2.5]
spring = 2.0

start = perf_counter()
opt = av.Minimize(device="cpu", units="metal")
opt.set_optimizer(
    av.AnisotropicCellRelax(P_target=target, alpha0=gain, max_scale=cap, relax_z=False)
)
opt.add_criterion(av.StressConverged(sigma_target=target, stol=stol, check_z=False))
opt.set_evaluator(Harmonic([spring] * 3, rest))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(length)
atoms = molpy.Block()
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.full(len(xyz), 12.0))
atoms.insert("atomic_number", np.full(len(xyz), 6, dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.arange(n, dtype=np.uint32))
bonds.insert("atomj", np.arange(n, 2 * n, dtype=np.uint32))
bonds.insert("type_id", kinds)
frame["bonds"] = bonds
opt.build()
cpu_setup = perf_counter() - start

start = perf_counter()
system = mm.System()
for _ in xyz:
    system.addParticle(12)
bond = mm.HarmonicBondForce()
bond.setUsesPeriodicBoundaryConditions(True)
for i, kind in enumerate(kinds):
    bond.addBond(i, i + n, rest[kind] / 10, 200 * spring * conversion)
system.addForce(bond)
context = mm.Context(
    system,
    mm.VerletIntegrator(0.001),
    mm.Platform.getPlatformByName("CPU"),
    {"Threads": str(threads)},
)
oracle_setup = perf_counter() - start
settings = dict(
    atoms=len(xyz),
    bonds=n,
    threads=threads,
    budget=steps,
    target_bar=target,
    gain=gain,
    cap=cap,
    stol_bar=stol,
    active="xy",
    atomiverse=av.__version__,
    openmm=mm.version.full_version,
    platform=context.getPlatform().getName(),
)
print(
    json.dumps(
        dict(
            settings,
            cpu_setup_s=cpu_setup,
            oracle_setup_s=oracle_setup,
            load_before=os.getloadavg(),
        )
    ),
    flush=True,
)

times = []
for run in range(6):  # warm both paths before measuring
    frame.box = molpy.Box.cube(length)
    for axis, column in zip("xyz", xyz.T, strict=True):
        np.asarray(frame["atoms"][axis])[:] = column
    start = perf_counter()
    result = opt.run(frame, steps)
    coords = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    energy = frame.meta["energy"]
    virial = np.asarray(frame.meta["stress"])
    edges = np.asarray(frame.box.lengths)
    cpu = perf_counter() - start

    positions = xyz.copy()
    box = np.full(3, length)
    context.setPeriodicBoxVectors(*(np.diag(box) / 10))
    context.setPositions(positions / 10)
    start = perf_counter()
    for update in range(steps + 1):
        state = context.getState(forces=True, energy=True)
        force = state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer
        ) / (10 * conversion)
        delta = positions[:n] - positions[n:]
        delta -= box * np.rint(delta / box)
        tensor = delta.T @ force[:n]
        excess = tensor.diagonal()[:2] * pressure_scale / box.prod() - target
        converged = update > 0 and np.max(np.abs(excess)) < stol
        if converged or update == steps:
            break
        scale = 1 + np.clip(gain * excess / pressure_scale, -cap, cap)
        box[:2] *= scale
        positions[:, :2] *= scale
        context.setPeriodicBoxVectors(*(np.diag(box) / 10))
        context.setPositions(positions / 10)
    potential = (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / conversion
    )
    expected = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    oracle = perf_counter() - start

    # One initial force evaluation and one per update, with no line search.
    if (
        result.iterations != update
        or update != steps
        or result.converged
        or converged
        or result.stop_reason
    ):
        raise ValueError("unexpected termination")
    residual = np.max(np.abs(virial[:2] * pressure_scale / edges.prod() - target))
    for actual, reference in (
        (residual, np.max(np.abs(excess))),
        (energy, potential),
        (edges, box),
        (coords, positions),
        (forces, force),
        (virial, expected),
    ):
        if not np.isfinite(actual).all() or not np.isfinite(reference).all():
            raise ValueError("nonfinite endpoint")
        np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=0)
    np.testing.assert_array_equal(coords[:, 2], xyz[:, 2])
    if edges[2] != length or virial[2] == 0:
        raise ValueError("lost masked reaction")
    if run:
        times.append((cpu, oracle))
        print(
            json.dumps(
                dict(
                    settings,
                    run=run,
                    t_s=cpu,
                    t_oracle_s=oracle,
                    cpu_updates=result.iterations,
                    oracle_updates=update,
                    inferred_cpu_force_evaluations=result.iterations + 1,
                    oracle_force_evaluations=update + 1,
                    energy_eV=energy,
                    oracle_energy_eV=potential,
                    box_A=edges.tolist(),
                    virial_eV=virial.tolist(),
                    residual_bar=float(residual),
                )
            ),
            flush=True,
        )

best_cpu, best_oracle = map(min, zip(*times, strict=True))
speed = (
    f"{best_oracle / best_cpu:.2f}x faster than OpenMM"
    if best_cpu <= best_oracle
    else f"{best_cpu / best_oracle:.2f}x slower than OpenMM"
)
print(
    json.dumps(
        dict(
            settings,
            load_after=os.getloadavg(),
            t_s=best_cpu,
            t_oracle_s=best_oracle,
            speed=speed,
        )
    )
)
