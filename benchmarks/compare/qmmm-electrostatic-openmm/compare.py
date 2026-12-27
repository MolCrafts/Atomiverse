"""Compare bare embedding with OpenMM. Set OMP_NUM_THREADS for both engines."""

import argparse
import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
import openmm as mm
from openmm import unit

threads = int(os.environ["OMP_NUM_THREADS"])
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--bulk", action="store_true", help="use 128 nuclei and 50,525 sites"
)
args = parser.parse_args()
radius, half_depth = (18, 4) if args.bulk else (10, 1)
grid = np.indices((2 * radius + 1,) * 3).reshape(3, -1).T - radius
if not args.bulk:
    # Keep the central 32 nuclei and their nearest 8,192 solvent sites.
    grid = grid[np.argsort((grid**2).sum(axis=1), kind="stable")[:8224]]
extent = np.array([2, 2, half_depth])
mask = np.all((grid >= -extent) & (grid < extent), axis=1)
rng = np.random.default_rng(804)
xyz = grid * 3.1 + rng.uniform(-0.25, 0.25, grid.shape)
qm = np.flatnonzero(mask)
sites = np.flatnonzero(~mask)
charge = np.where(mask, 0.0, rng.uniform(-0.5, 0.5, len(grid)))
# The entire solvent is in the embedding sphere about the central nucleus.
cutoff = 100.0
center = xyz[np.all(grid == 0, axis=1)][0]
assert np.max(np.linalg.norm(xyz - center, axis=1)) < cutoff
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("qm", mask.astype(np.uint64))
atoms.insert("charge", charge)
atoms.insert("atomic_number", np.ones(len(grid), np.uint64))
atoms.insert("type_id", np.ones(len(grid), np.uint64))
frame["atoms"] = atoms
term = av.QmmmElectrostatic([], 10.0, cutoff)
term.set_engine(av.NuclearSiteEngine())
driver = av.Evaluate(units="metal").set_evaluator(term)

ev = 96.48533212331002
system = mm.System()
force = mm.CustomNonbondedForce("K*q1*q2/r")
force.addGlobalParameter("K", 27.211386245988 / 1.8897261245650618 * ev / 10)
force.addPerParticleParameter("q")
for q in np.where(mask, 1.0, charge):
    system.addParticle(1.0)
    force.addParticle([q])
force.addInteractionGroup(qm.tolist(), sites.tolist())
force.setNonbondedMethod(force.NoCutoff)
system.addForce(force)


def evaluate():
    for name, values in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(name, values.copy())
    driver.run(frame)
    return frame.meta["energy"], np.column_stack(
        [frame["atoms"]["f" + d] for d in "xyz"]
    )


def openmm_result(context):
    context.setPositions(xyz * unit.angstrom)
    state = context.getState(energy=True, forces=True)
    kj = unit.kilojoule_per_mole
    return (
        state.getPotentialEnergy().value_in_unit(kj) / ev,
        state.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer) / (10 * ev),
    )


# The CPU platform uses float buffers. Check all components against Reference.
reference = mm.Context(
    system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
)
expected, forces = openmm_result(reference)
del reference
energy, actual = evaluate()
np.testing.assert_allclose(energy, expected, rtol=1e-8, atol=0)
np.testing.assert_allclose(actual, forces, rtol=1e-8, atol=0)
assert np.linalg.norm(actual.sum(axis=0)) <= 1e-9
assert np.linalg.norm(term.last_force_residual()) <= 1e-9

cpu = mm.Context(
    system,
    mm.VerletIntegrator(0.001),
    mm.Platform.getPlatformByName("CPU"),
    {"Threads": str(threads)},
)
openmm_result(cpu)
settings = {
    "openmm": mm.version.full_version,
    "threads": threads,
    "atoms": len(grid),
    "nuclei": len(qm),
    "sites": len(sites),
    "pairs": len(qm) * len(sites),
    "scf_iterations": 0,
    "cores": os.cpu_count(),
}
print(
    json.dumps(
        {
            **settings,
            "load_before": os.getloadavg(),
            "reference_eV": expected,
            "max_abs_force": np.max(abs(forces - actual)),
        }
    ),
    flush=True,
)
for _ in range(5):
    start = perf_counter()
    energy, actual = evaluate()
    middle = perf_counter()
    oracle, _forces = openmm_result(cpu)
    end = perf_counter()
    print(
        json.dumps(
            {
                **settings,
                "t_s": middle - start,
                "t_oracle_s": end - middle,
                "energy_eV": energy,
                "oracle_eV": oracle,
            }
        ),
        flush=True,
    )
print(json.dumps({**settings, "load_after": os.getloadavg()}))
