"""Public Minimize.run checkpoints from regressions/minimizer/fire-quadratic."""

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp
from atomiverse.minimizer import FIRE, ForceConverged, Minimize
from atomiverse.potentials.bond import Harmonic


# Keep the irrational checkpoint on every FP64 backend. Also run the
# binary fractions on CPU so both sets of reference values are checked.
fp64 = [
    ("capped-drift", 1 / 8, 1, 1, 3 / 8, [1], [7 / 8]),
    ("first-reset", 0, 4, 4, 3 / 8, [1], [-7315 / 16384]),
    (
        "global-mixing",
        15 / 16,
        2,
        2,
        3 / 8,
        [1, 1],
        [-0.05144018039019871, -0.6629800601300662],
    ),
]
exact = [
    ("binary-cap", 1 / 16, 1, 1, 3 / 8, [1], [15 / 16]),
    # M(1/4)^3 gives q = -13/64, then the reset multiplies by 15/16.
    ("binary-reset", 0, 4, 4, 1 / 4, [1], [-195 / 1024]),
    # Only the stiff bond clips. u=(-1,-6), F=(-3,-1/2) give |u|/|F|=2.
    ("binary-mixing", 47 / 32, 2, 2, 3 / 8, [1, 3 / 2], [-5 / 16, -7 / 8]),
    ("early-stop", 0, 2**40, 2, 3 / 8, [1], [5 / 16]),
]
cases = {"cpu": fp64 + exact}
if hasattr(_cpp, "_CudaMinimize"):
    cases["cuda"] = fp64 + exact if _cpp._cuda_precision == "double" else exact


def _stored_force(force):
    # force_codec.h uses OpenMM ticks per kJ/mol/nm. For these forces
    # the FP32 product is already integral. Retrieval uses the FP64 scale.
    scale = 2**32 * 964.8533212331002
    return (np.float32(force) * np.float32(scale)).astype(np.float64) / scale


@pytest.mark.parametrize(
    "device,cap,budget,steps,dt_max,initial,offsets",
    [
        pytest.param(device, *args, id=f"{device}-{name}")
        for device, checkpoints in cases.items()
        for name, *args in checkpoints
    ],
)
def test_run_fire_quadratic(device, cap, budget, steps, dt_max, initial, offsets):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(64)
    n = 2 * len(offsets)
    atoms = molpy.Block()
    q = np.array(initial, dtype=np.float64)
    atoms.insert("x", np.column_stack((14 - q, 18 + q)).ravel())
    atoms.insert("y", np.repeat([16.0, 32.0], 2)[:n])
    atoms.insert("z", np.full(n, 16.0))
    atoms.insert("mass", np.ones(n))
    atoms.insert("atomic_number", np.ones(n, dtype=np.uint32))
    for axis in "xyz":
        atoms.insert("v" + axis, np.full(n, 0.125))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, indices in (("atomi", [0, 2]), ("atomj", [1, 3]), ("type_id", [0, 1])):
        bonds.insert(key, np.array(indices[: len(offsets)], dtype=np.uint32))
    frame["bonds"] = bonds

    opt = Minimize(device=device, units="metal")
    opt.set_optimizer(FIRE(1 / 4, dt_max, 1, 3 / 2, 1 / 2, 1 / 2, 1 / 2, cap))
    opt.set_evaluator(Harmonic([1, 4], [4, 4]))
    early = steps < budget
    if early:
        opt.add_criterion(ForceConverged(2, 1, 1, 1, 2))
    result = opt.run(frame, budget)
    assert result.iterations == steps
    assert result.converged == early
    assert result.stop_reason == ("force_converged" if early else "")
    precision = "double" if device == "cpu" else _cpp._cuda_precision
    # Only mixed integration retains the tick conversion error in x.
    # All force evaluations see the binary offsets in FP32 coordinates.
    position = offsets
    if precision == "mixed":
        if early or steps == 4:
            # Sum the first two kicks. A reset discards velocity after
            # the third drift and halves the timestep for the fourth.
            f0, f1, f2, f3 = _stored_force([-4, -3, -5 / 4, 13 / 16])
            q2 = 1 + (2 * f0 + f1) / 16
            position = [q2] if early else [q2 + (f0 + f1 + f2) / 16 + f3 / 64]
        elif steps == 2:
            # u and F are reversed pairs up to a power of two, so the
            # norm ratio remains exactly two after tick conversion.
            u = _stored_force([-4, -24]) / 4
            force = _stored_force([-3, -1 / 2])
            position = [1 + u[0] / 4, 1 / 32] + (u / 2 + 5 * force / 4) / 4
    x = np.asarray(frame["atoms"]["x"])
    np.testing.assert_allclose(x[1::2] - 18, position, rtol=1e-9, atol=0)
    np.testing.assert_allclose(14 - x[::2], position, rtol=1e-9, atol=0)

    right = -4 * np.array([1, 4][: len(offsets)]) * offsets
    stored = right if precision == "double" else _stored_force(right)
    np.testing.assert_allclose(
        frame.meta["energy"], -right @ offsets, rtol=1e-9, atol=0
    )
    np.testing.assert_allclose(
        frame["atoms"]["fx"],
        np.column_stack((-stored, stored)).ravel(),
        rtol=1e-9,
        atol=0,
    )
    np.testing.assert_allclose(
        frame.meta["stress"],
        [(4 + 2 * np.array(offsets)) @ right, 0, 0, 0, 0, 0],
        rtol=1e-9,
        atol=0,
    )
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["v" + axis], 0.125)
    with pytest.raises(RuntimeError, match="already run"):
        opt.set_optimizer(FIRE())
