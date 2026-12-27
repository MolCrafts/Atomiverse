"""Time public CPU Minimize against CUDA or OpenMM Reference for periodic joint relaxation."""

import argparse
import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from atomiverse.minimizer import (
    ForceConverged,
    JointIsotropicRelax,
    Minimize,
    PressureConverged,
)
from atomiverse.potentials.bond import Harmonic


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--device",
    choices=("both", "cuda"),
    help="compare CPU and CUDA or profile CUDA alone",
)
args = parser.parse_args()

assert os.environ["OMP_NUM_THREADS"] == os.environ["OPENBLAS_NUM_THREADS"] == "1"
conversion = 96.48533212331002
bulk = 1602176.634
steps = 8
step, gain, cap = 0.015, 0.05, 0.125
ptol = 1e-12
tolerances = (0.05, 0.03, 0.002, 0.001, 1e-5)
density = 0.05
count = 24576
edge = (2 * count / density) ** (1 / 3)
rng = np.random.default_rng(1234)
centers = rng.uniform(0, edge, (count, 3))
direction = rng.uniform(0.2, 1, centers.shape) * rng.choice([-1, 1], centers.shape)
direction /= np.linalg.norm(direction, axis=1, keepdims=True)
offset = direction * rng.uniform(1.35, 1.65, (count, 1))
xyz = np.vstack((centers - offset, centers + offset)) % edge
crossing = np.any(abs(xyz[:count] - xyz[count:]) > edge / 2, axis=1).sum()
assert crossing > 0

devices = ("cpu", "cuda") if args.device == "both" else (args.device or "cpu",)
optimizers = {}
for device in devices:
    opt = Minimize(device=device, units="metal")
    opt.set_optimizer(JointIsotropicRelax(atom_step=step, alpha0=gain, max_scale=cap))
    opt.add_criterion(PressureConverged(P_target=0, ptol=ptol))
    opt.add_criterion(ForceConverged(*tolerances))
    opt.set_evaluator(Harmonic([2], [4]))
    opt.build()
    optimizers[device] = opt
initial = molpy.Frame()
initial.meta["units_style"] = "metal"
initial.box = molpy.Box.cube(edge)
atoms = molpy.Block()
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.full(len(xyz), 12.0))
atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
initial["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", np.arange(count, dtype=np.uint32))
bonds.insert("atomj", np.arange(count, 2 * count, dtype=np.uint32))
bonds.insert("type_id", np.zeros(count, dtype=np.uint32))
initial["bonds"] = bonds

if not args.device:
    import openmm as mm
    from openmm import unit

    system = mm.System()
    for _ in xyz:
        system.addParticle(12)
    spring = mm.HarmonicBondForce()
    spring.setUsesPeriodicBoundaryConditions(True)
    for i in range(count):
        spring.addBond(i, i + count, 0.4, 400 * conversion)
    system.addForce(spring)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )


def reference():
    positions, length = xyz, edge
    previous = delta = None
    for iteration in range(steps + 1):
        context.setPeriodicBoxVectors(*(np.eye(3) * (length / 10)))
        context.setPositions(positions / 10)
        state = context.getState(energy=True, forces=True)
        energy = (
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            / conversion
        )
        forces = (
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.angstrom
            )
            / conversion
        )
        # Each endpoint feels just one spring, including across a box face.
        d = positions[:count] - positions[count:]
        d -= length * np.rint(d / length)
        virial = d.T @ forces[:count]
        pressure = bulk * np.trace(virial) / (3 * length**3)
        squared = np.einsum("ij,ij->i", forces, forces)
        maximum = np.sqrt(squared.max())
        if iteration:
            metrics = (
                maximum,
                np.sqrt(squared.mean() / 3),
                np.abs(delta).max(),
                np.sqrt(np.mean(delta**2)),
                abs(energy - previous) if iteration > 1 else 1e30,
            )
            if abs(pressure) < ptol and np.all(np.less(metrics, tolerances)):
                raise AssertionError(f"early convergence at {iteration}")
        if iteration == steps:
            break
        previous = energy
        scale = 1 + np.clip(gain * pressure / bulk, -cap, cap)
        updated = scale * (
            positions + (step / maximum if maximum > 1e-30 else 0) * forces
        )
        delta = updated - positions
        positions = updated
        length *= scale
    return (
        positions,
        forces,
        energy,
        length,
        virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        pressure,
    )


settings = dict(
    atomiverse=av.__version__,
    devices=devices,
    atoms=len(xyz),
    bonds=count,
    boundary_bonds=int(crossing),
    atoms_per_A3=density,
    threads=1,
    atom_step_A=step,
    alpha=gain,
    max_scale=cap,
    target_bar=0,
    ptol_bar=ptol,
    force_displacement_energy_tolerances=tolerances,
    steps=steps,
    evaluations_each=steps + 1,
)
if not args.device:
    settings.update(openmm=mm.version.full_version, platform="Reference")
print(json.dumps(dict(settings, load_before=os.getloadavg())), flush=True)
times = []
for run in range(6):
    elapsed = {}
    endpoints = []
    for device, opt in optimizers.items():
        frame = initial.copy()
        start = perf_counter()
        result = opt.run(frame, steps)
        atoms = frame["atoms"]
        coords = np.column_stack([atoms[key] for key in "xyz"])
        forces = np.column_stack([atoms["f" + key] for key in "xyz"])
        energy = frame.meta["energy"]
        box = np.asarray(frame.box.matrix)
        stress = np.asarray(frame.meta["stress"])
        pressure = bulk * stress[:3].mean() / frame.box.volume()
        elapsed[f"t_{device}_s"] = perf_counter() - start
        assert result.iterations == steps and not result.converged
        settings[f"{device}_iterations"] = result.iterations
        np.testing.assert_array_equal(atoms["tag"], np.arange(1, len(xyz) + 1))
        endpoints.append((coords, forces, energy, box, stress, pressure))
    if not args.device:
        start = perf_counter()
        target, force, potential, length, virial, mean = reference()
        elapsed["t_oracle_s"] = perf_counter() - start
        settings["oracle_iterations"] = steps
        endpoints.append((target, force, potential, np.eye(3) * length, virial, mean))
    for endpoint in endpoints:
        assert all(np.isfinite(value).all() for value in endpoint)
    if args.device != "cuda":
        expected, actual = endpoints
        for value, target in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, target, rtol=1e-9, atol=0)
    if run:
        times.append(elapsed)
        print(
            json.dumps(
                dict(
                    settings,
                    **elapsed,
                    run=run,
                    energy_eV=endpoints[0][2],
                    comparison_eV=endpoints[-1][2],
                )
            ),
            flush=True,
        )
best = {key: min(row[key] for row in times) for key in times[0]}
print(json.dumps(dict(settings, **best, load_after=os.getloadavg())))
