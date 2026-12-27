"""Run the public minimizer at the analytic stationary geometry."""

import argparse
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

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
device = parser.parse_args().device
delta = 1e-5
for backend in ("cpu", "cuda") if device == "cuda" else ("cpu",):
    for shift, budget in ((0, 250), (delta, 0), (delta, 1)):
        sample = frame.copy()
        opt = av.Minimize(device=backend, units="metal")
        opt.set_optimizer(av.LBFGS(memory=5, alpha0=1.0, max_ls=40))
        opt.add_criterion(av.ForceConverged(1e-9, 1e-9, 1e-9, 1e-9, 1e-13))
        opt.set_neighbor(av.NeighborList(1.5, 0.3))
        opt.set_evaluator(av.PairLJCut(1.0, (19 / 40) ** (1 / 6), 1.5, s12=1.0))
        opt.set_evaluator(av.BondHarmonic([57 / 200 + shift], [2.0]))
        result = opt.run(sample, budget)
        xyz = np.column_stack([sample["atoms"][axis] for axis in "xyz"])
        forces = np.column_stack([sample["atoms"]["f" + axis] for axis in "xyz"])
        u = sample.meta["energy"]
        stress = np.asarray(sample.meta["stress"])
        print(
            json.dumps(
                dict(
                    atomiverse=av.__version__,
                    device=backend,
                    shift=shift,
                    budget=budget,
                    converged=result.converged,
                    stop_reason=result.stop_reason,
                    iterations=result.iterations,
                    energy_eV=u,
                    xyz_A=xyz.tolist(),
                    forces_eV_A=forces.tolist(),
                    stress_eV=stress.tolist(),
                )
            ),
            flush=True,
        )
        origin = [[5, 5, 5], [6, 5, 5]]
        if shift:
            if budget == 0:
                np.testing.assert_allclose(
                    forces,
                    [[-2 * shift, 0, 0], [2 * shift, 0, 0]],
                    rtol=1e-9,
                    atol=0,
                )
                assert np.max(np.abs(forces)) > 1e-9
            else:
                assert result.iterations == 1 and xyz[1, 0] - xyz[0, 0] > 1
            continue
        np.testing.assert_array_equal(xyz, origin)
        assert np.isfinite(forces).all() and np.max(np.abs(forces)) <= 1e-9
        np.testing.assert_allclose(stress, 0, atol=1e-9)
        assert abs(u - float(energy)) <= 1e-12
        assert result.converged and result.stop_reason == "force_converged"
        assert result.iterations == 2
        if backend == "cpu":
            cpu = u, forces, stress
        else:
            np.testing.assert_allclose(u, cpu[0], rtol=1e-9, atol=0)
            for actual, reference in zip((forces, stress), cpu[1:], strict=True):
                np.testing.assert_allclose(actual, reference, rtol=1e-9, atol=0)
