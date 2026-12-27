"""Public Minimize.run checkpoints from regressions/minimizer/fire-quadratic."""

import molpy
import numpy as np
import pytest
from atomiverse.minimizer import FIRE, ForceConverged, Minimize
from atomiverse.potentials.bond import Harmonic


@pytest.mark.parametrize(
    "cap,budget,steps,offsets",
    [
        pytest.param(0, 4, 4, [-7315 / 16384], id="first-reset"),
        pytest.param(
            15 / 16,
            2,
            2,
            [-0.05144018039019871, -0.6629800601300662],
            id="global-mixing",
        ),
        pytest.param(0, 2**40, 2, [5 / 16], id="early-stop"),
    ],
)
def test_run_fire_quadratic(cap, budget, steps, offsets):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(64)
    n = 2 * len(offsets)
    atoms = molpy.Block()
    atoms.insert("x", np.tile([13.0, 19.0], len(offsets)))
    atoms.insert("y", np.repeat([16.0, 32.0], 2)[:n])
    atoms.insert("z", np.full(n, 16.0))
    atoms.insert("mass", np.ones(n))
    atoms.insert("atomic_number", np.ones(n, dtype=np.uint32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, indices in (("atomi", [0, 2]), ("atomj", [1, 3]), ("type_id", [0, 1])):
        bonds.insert(key, np.array(indices[: len(offsets)], dtype=np.uint32))
    frame["bonds"] = bonds

    opt = Minimize(device="cpu", units="metal")
    opt.set_optimizer(FIRE(1 / 4, 3 / 8, 1, 3 / 2, 1 / 2, 1 / 2, 1 / 2, cap))
    opt.set_evaluator(Harmonic([1, 4], [4, 4]))
    early = steps < budget
    if early:
        opt.add_criterion(ForceConverged(2, 1, 1, 1, 2))
    result = opt.run(frame, budget)
    assert result.iterations == steps
    assert result.converged == early
    assert result.stop_reason == ("force_converged" if early else "")
    x = np.asarray(frame["atoms"]["x"])
    np.testing.assert_allclose(x[1::2] - 18, offsets, rtol=1e-9, atol=0)
    np.testing.assert_allclose(14 - x[::2], offsets, rtol=1e-9, atol=0)
