"""Run the public CPU minimizer at the analytic stationary geometry."""

import json

import atomiverse as av
import molpy
import numpy as np

from pin import energy

atoms = molpy.Block()
atoms.insert("x", np.array([5.0, 6.0]))
for axis in "yz":
    atoms.insert(axis, np.full(2, 5.0))
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.ones(2, dtype=np.uint32))
atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))
bonds = molpy.Block()
for key, index in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
    bonds.insert(key, np.array([index], dtype=np.uint32))
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame["atoms"] = atoms
frame["bonds"] = bonds
frame.box = molpy.Box.cube(20.0)

opt = av.Minimize(device="cpu", units="metal")
opt.set_optimizer(av.LBFGS(memory=5, alpha0=1.0, max_ls=40))
opt.add_criterion(av.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
opt.set_neighbor(av.NeighborList(1.5, 0.3))
opt.set_evaluator(av.PairLJCut(1.0, (19 / 40) ** (1 / 6), 1.5, s12=1.0))
opt.set_evaluator(av.BondHarmonic([57 / 200], [2.0]))
result = opt.run(frame, 250)
xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
print(
    json.dumps(
        {
            "atomiverse": av.__version__,
            "converged": result.converged,
            "stop_reason": result.stop_reason,
            "iterations": result.iterations,
            "energy_eV": frame.meta["energy"],
            "xyz_A": xyz.tolist(),
            "forces_eV_A": forces.tolist(),
        }
    )
)
np.testing.assert_array_equal(xyz, [[5, 5, 5], [6, 5, 5]])
assert np.isfinite(forces).all() and np.max(np.abs(forces)) <= 1e-9
assert abs(frame.meta["energy"] - float(energy)) <= 1e-12
assert result.converged and result.stop_reason == "force_converged"
assert result.iterations == 2
