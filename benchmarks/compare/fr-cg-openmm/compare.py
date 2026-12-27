"""Compare fixed-budget Fletcher-Reeves runs on harmonic dimers or a strained lattice."""

import argparse
import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from atomiverse.potentials.bond import Harmonic

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--network",
    action="store_true",
    help="use a connected 32³ lattice instead of dimers",
)
parser.add_argument(
    "--cuda", action="store_true", help="pair CPU with CUDA instead of OpenMM"
)
args = parser.parse_args()
network = args.network

conversion = 96.48533212331002
threads = int(os.environ["OMP_NUM_THREADS"])
steps = 8
alpha = 0.025
k = np.array([1.0, 2.0, 3.0]) / 4
if network:
    side = 32
    grid = np.indices((side,) * 3).reshape(3, -1).T
    xyz = 16.0 + 9.0 * grid + 0.5 * (grid % 2)
    # One forward bond per axis, excluding the outer face on that axis.
    atomi, kinds = np.where(grid < side - 1)
    atomj = atomi + np.array([side**2, side, 1])[kinds]
else:
    centers = np.indices((32, 32, 24)).reshape(3, -1).T * 16.0 + 8
    atomi = np.arange(len(centers))
    atomj = atomi + len(centers)
    kinds = atomi % len(k)
    offset = np.eye(3)[kinds] * (4.5 + atomi[:, None] % 5 / 8)
    xyz = np.vstack((centers - offset, centers + offset))

settings = {
    "topology": "network" if network else "dimers",
    "bonds": len(atomi),
    "atoms": len(xyz),
    "threads": threads,
    "alpha_A2_eV": alpha,
    "iterations": steps,
    "stopping": "fixed budget, all thresholds zero",
    "atomiverse": av.__version__,
}

start = perf_counter()
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(512)
atoms = molpy.Block()
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column.copy())
atoms.insert("mass", np.ones(len(xyz)))
atoms.insert("atomic_number", np.ones(len(xyz), dtype=np.uint32))
frame["atoms"] = atoms
bonds = molpy.Block()
bonds.insert("atomi", atomi.astype(np.uint32))
bonds.insert("atomj", atomj.astype(np.uint32))
bonds.insert("type_id", kinds.astype(np.uint32))
frame["bonds"] = bonds


def optimizer(device):
    opt = av.Minimize(
        device=device, units="metal", convergence=av.ForceConverged(0, 0, 0, 0, 0)
    )
    opt.set_optimizer(av.CG(alpha, fixed_fletcher_reeves=True))
    opt.set_evaluator(Harmonic(k.tolist(), [8.0] * len(k)))
    opt.build()
    return opt


cpu_opt = optimizer("cpu")
settings["cpu_setup_s"] = perf_counter() - start
start = perf_counter()
if args.cuda:
    cuda_opt = optimizer("cuda")
    settings["cuda_setup_s"] = perf_counter() - start
else:
    import openmm as mm
    from openmm import unit

    settings["openmm"] = mm.version.full_version
    system = mm.System()
    for _ in xyz:
        system.addParticle(1)
    bond = mm.HarmonicBondForce()
    for i, j, stiffness in zip(
        atomi, atomj, 2 * k[kinds] * 100 * conversion, strict=True
    ):
        bond.addBond(int(i), int(j), 0.8, stiffness)
    system.addForce(bond)
    integrator = mm.CustomIntegrator(alpha / (100 * conversion))
    for name in ("n", "p", "s", "beta", "potential"):
        integrator.addGlobalVariable(name, 0)
    integrator.addPerDofVariable("d", 0)
    integrator.addComputeGlobal("potential", "energy")
    integrator.addComputeSum("n", "f*f")
    integrator.addComputeSum("s", "-f*d")
    integrator.addComputeGlobal("beta", "n*(1-step(s-p))/(p+delta(p))")
    integrator.addComputePerDof("d", "f+beta*d")
    integrator.addComputeGlobal("p", "n")
    integrator.addComputePerDof("x", "x+dt*d")
    context = mm.Context(
        system,
        integrator,
        mm.Platform.getPlatformByName("CPU"),
        {"Threads": str(threads)},
    )
    settings["oracle_setup_s"] = perf_counter() - start
print(json.dumps(dict(settings, load_before=os.getloadavg())), flush=True)


def measure(opt):
    for axis, column in zip("xyz", xyz.T, strict=True):
        np.asarray(frame["atoms"][axis])[:] = column
    start = perf_counter()
    result = opt.run(frame, steps)
    coords = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    energy = frame.meta["energy"]
    elapsed = perf_counter() - start
    assert result.iterations == steps

    return elapsed, coords, forces, energy


times = []
for run in range(6):  # untimed comparison first
    cpu, coords, forces, energy = measure(cpu_opt)
    if args.cuda:
        cuda, target, force, potential = measure(cuda_opt)
        pair = {"t_cuda_s": cuda, "cuda_eV": potential}
    else:
        context.setPositions(xyz * unit.angstrom)
        integrator.setGlobalVariableByName("p", 0)
        integrator.setPerDofVariableByName("d", np.zeros_like(xyz))
        before = context.getStepCount()
        start = perf_counter()
        integrator.step(steps)
        state = context.getState(positions=True, forces=True, energy=True)
        target = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        force = (
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.angstrom
            )
            / conversion
        )
        potential = (
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            / conversion
        )
        oracle = perf_counter() - start
        assert context.getStepCount() - before == steps
        pair = {"t_oracle_s": oracle, "oracle_eV": potential}
    if run:
        times.append((cpu, cuda if args.cuda else oracle))
        print(
            json.dumps(dict(settings, run=run, t_s=cpu, energy_eV=energy, **pair)),
            flush=True,
        )
    for actual, reference in ((coords, target), (forces, force), (energy, potential)):
        np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=0)
best, reference = np.min(times, axis=0)
key = "t_cuda_s" if args.cuda else "t_oracle_s"
print(
    json.dumps(dict(settings, t_s=best, load_after=os.getloadavg(), **{key: reference}))
)
