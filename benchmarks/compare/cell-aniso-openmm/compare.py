"""Time diagonal cell updates against periodic OpenMM CPU harmonic bonds."""

import argparse
import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from atomiverse.potentials.bond import Harmonic

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--atoms", type=int, default=32768)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--repeat", type=int, default=5)
parser.add_argument(
    "--device",
    choices=("cpu", "cuda", "both"),
    help="time only Atomiverse, alternating CPU and CUDA for both",
)
args = parser.parse_args()
if args.atoms < 27 or args.steps < 1 or args.repeat < 1:
    parser.error("need at least 27 atoms and positive update and repetition counts")

threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
conversion = 96.48533212331002
pressure_scale = 1602176.634
target = pressure_scale / 4096
gain, cap, stol = 0.04, 0.05, 1e-12
steps = args.steps

# Fill a connected cubic grid, translating it across all three periodic faces.
side = int(np.ceil(np.cbrt(args.atoms)))
length = 8.0 * side
ids = np.arange(args.atoms, dtype=np.uint32)
grid = np.column_stack(np.unravel_index(ids, (side,) * 3))
xyz = (grid * 8.0 - 4.0) % length
images = grid == 0
# Alternating rest lengths keep interior forces nonzero under uniform strain.
axis, end = np.nonzero(grid.T)
begin = end - np.array([side**2, side, 1])[axis]
kinds = (2 * axis + grid[end, axis] % 2).astype(np.uint32)
rest = [7.25, 9.25, 6.75, 8.75, 7.5, 9.5]
spring = 2.0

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
bonds.insert("atomi", begin.astype(np.uint32))
bonds.insert("atomj", end.astype(np.uint32))
bonds.insert("type_id", kinds)
frame["bonds"] = bonds
settings = dict(
    atoms=len(xyz),
    bonds=len(kinds),
    threads=threads,
    budget=steps,
    target_bar=target,
    gain=gain,
    cap=cap,
    stol_bar=stol,
    active="xy",
    atomiverse=av.__version__,
)
devices = ("cpu", "cuda") if args.device == "both" else (args.device or "cpu",)
optimizers = {}
for device in devices:
    start = perf_counter()
    opt = av.Minimize(device=device, units="metal")
    opt.set_optimizer(
        av.AnisotropicCellRelax(
            P_target=target, alpha0=gain, max_scale=cap, relax_z=False
        )
    )
    opt.add_criterion(av.StressConverged(sigma_target=target, stol=stol, check_z=False))
    opt.set_evaluator(Harmonic([spring] * len(rest), rest))
    opt.build()
    optimizers[device] = opt
    settings[f"{device}_setup_s"] = perf_counter() - start

if not args.device:
    import openmm as mm
    from openmm import unit

    start = perf_counter()
    system = mm.System()
    for _ in xyz:
        system.addParticle(12)
    bond = mm.HarmonicBondForce()
    bond.setUsesPeriodicBoundaryConditions(True)
    for i, j, kind in zip(begin.tolist(), end.tolist(), kinds, strict=True):
        bond.addBond(i, j, rest[kind] / 10, 200 * spring * conversion)
    system.addForce(bond)
    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("CPU"),
        {"Threads": str(threads)},
    )
    oracle_setup = perf_counter() - start
    settings.update(
        openmm=mm.version.full_version,
        platform=context.getPlatform().getName(),
        oracle_setup_s=oracle_setup,
    )

print(json.dumps(dict(settings, load_before=os.getloadavg())), flush=True)
times = []
for run in range(args.repeat + 1):
    measurements = {}
    for device, opt in optimizers.items():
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
        measurements[device] = perf_counter() - start
        endpoint = (coords, forces, energy, virial, edges)
        if not all(np.isfinite(value).all() for value in endpoint):
            raise ValueError(f"{device}: nonfinite endpoint")
        residual = np.max(np.abs(virial[:2] * pressure_scale / edges.prod() - target))
        if not np.isfinite(residual):
            raise ValueError(f"{device}: nonfinite pressure residual")
        if result.iterations != steps or result.converged or result.stop_reason:
            raise ValueError(f"{device}: unexpected termination")
        if args.device == "both":
            if device == "cpu":
                reference_endpoint = tuple(np.copy(value) for value in endpoint)
            else:
                for value, ref in zip(endpoint, reference_endpoint, strict=True):
                    np.testing.assert_allclose(value, ref, rtol=1e-9, atol=0)

    np.testing.assert_array_equal(coords[:, 2], xyz[:, 2])
    if edges[2] != length or virial[2] == 0:
        raise ValueError("lost masked reaction")
    if args.device:
        if run:
            print(
                json.dumps(
                    dict(
                        settings,
                        run=run,
                        seconds=measurements,
                        updates=result.iterations,
                        energy_eV=energy,
                        box_A=edges.tolist(),
                        virial_eV=virial.tolist(),
                        residual_bar=float(residual),
                    )
                ),
                flush=True,
            )
        continue

    cpu = measurements["cpu"]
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
        # With unwrapped coordinates each pair contributes (ri-rj) Fi.
        # Axial bonds have identically zero shear.
        diagonal = np.einsum("ij,ij->j", positions - images * box, force)
        excess = diagonal[:2] * pressure_scale / box.prod() - target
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
    expected = np.r_[diagonal, 0, 0, 0]
    oracle = perf_counter() - start

    if update != steps or converged:
        raise ValueError("unexpected OpenMM termination")
    for actual, reference in (
        (residual, np.max(np.abs(excess))),
        (energy, potential),
        (edges, box),
        (coords, positions),
        (forces, force),
        (virial, expected),
    ):
        if not np.isfinite(reference).all():
            raise ValueError("OpenMM: nonfinite endpoint")
        np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=0)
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

if args.device:
    print(json.dumps(dict(load_after=os.getloadavg())))
    raise SystemExit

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
