"""Joint Gaussian history through public Verlet MD."""

import gc
from math import cos, exp, pi, sin

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH", "ATV_BUILD_MD")

import atomiverse as atv

_A = (1.75, pi / 3, 2 * pi / 3)
_B = (2, pi / 2, pi / 2)
_C = (2.25, pi / 2, pi / 2)
_WIDTHS = [0.5, pi / 6, pi / 3]


def _place(frame, point):
    r, angle, phi = point
    xyz = 8 + np.array([[r * cos(angle), r * sin(angle), 0], [0, 0, 0], [2, 0, 0], [2, cos(phi), sin(phi)]])
    for axis, column in zip("xyz", xyz.T, strict=True):
        frame["atoms"].insert(axis, column.copy())


def _frame(units="lj"):
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("mass", np.ones(4))
    for axis in "xyz":
        atoms.insert("v" + axis, np.zeros(4))
    frame["atoms"] = atoms
    _place(frame, _A)
    return frame


def _cvs():
    return [atv.bias.DistanceCV(1, 2), atv.bias.AngleCV(1, 2, 3), atv.bias.DihedralCV(1, 2, 3, 4)]


def _driver(bias, units="lj", dt=0.0):
    md = atv.md.MD(units=units)
    md.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    md.set_evaluator(bias)
    return md


def _check(actual, expected):
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    assert np.all(np.abs(actual - expected) <= np.where(expected == 0, 1e-10, 1e-8 * np.abs(expected))), (
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "units, temperature, kb, scale",
    [
        ("lj", 1, 1, 1),
        ("metal", 300, 1.380649e-23 / 1.602176634e-19, 1),
        ("real", 300, 1.380649e-23 * 6.02214076e23 / 4184, 1.602176634e-19 * 6.02214076e23 / 4184),
    ],
)
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("gamma", [1, 10])
def test_run_joint_hills_and_cartesian_derivatives(units, temperature, kb, scale, dim, gamma):
    # Barducci, Bussi & Parrinello, PRL 100, 020603 (2008), Eq. 3 and Gaussian height.
    # At B the first hill's exponent is -5/8 (distance, angle) or -3/4 (also torsion).
    # At B and C the legs are along +y, +x and +z. Differentiate at fixed history.
    h0 = 0.1 * scale
    frame = _frame(units)
    bias = atv.bias.Metadynamics(_cvs()[:dim], h0, _WIDTHS[:dim], temperature, gamma, pace=2)
    md = _driver(bias, units)
    heights = []
    for m, steps, point in [
        (1, 1, _A),
        (2, 1, _A),
        (3, 1, _A),
        (4, 0, _B),
        (4, 1, _B),
        (5, 1, _B),
        (6, 0, _C),
        (6, 1, _C),
        (7, 1, _C),
    ]:
        _place(frame, point)
        md.run(frame, steps)
        r = point[0]
        x = h0 * exp(-2 * (r - 1.75) ** 2 - 0.5) * (1 if dim == 2 else exp(-1 / 8)) if m >= 4 else 0
        y = heights[1] * exp(-2 * (r - 2) ** 2) if m >= 6 else 0
        old = x + y
        added = 0
        if m in (3, 5, 7):
            added = h0 if gamma == 1 else h0 * exp(-old / ((gamma - 1) * kb * temperature))
            heights.append(added)
        u = 4 * ((r - 1.75) * x + (r - 2) * y)
        v = 6 * x / pi
        w = -1.5 * x / pi if dim == 3 else 0
        forces = [[-v / r, u, -w / r], [v / r, -u + v / 2, w / r], [0, w - v / 2, 0], [0, -w, 0]]
        assert bias.n_hills() == (m - 1) // 2
        _check(bias.last_cv(), point[:dim])
        _check(bias.last_bias_energy(), old + added)
        _check(bias.heights(), heights)
        _check(bias.centers(), [c[:dim] for c in (_A, _B, _C)[: len(heights)]])
        _check(frame.meta["energy"], old + added)
        _check(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), forces)
        _check(frame.meta["stress"], [0, r * u, 0, -v, 0, -w])


def test_constructor_owns_ordered_copies_and_read_only_parameters():
    cvs = _cvs()
    bias = atv.bias.Metadynamics(cvs, height=0.1, sigma=_WIDTHS, temperature=300)
    for original, copy in zip(cvs, bias.cvs, strict=True):
        assert type(copy) is type(original) and copy is not original
    assert (bias.height, bias.sigma, bias.temperature, bias.bias_factor, bias.pace) == (0.1, _WIDTHS, 300, 10, 10)
    assert (bias.ndim, bias.device) == (3, "cpu")
    for name in ("cvs", "height", "sigma", "temperature", "bias_factor", "pace", "ndim", "device"):
        with pytest.raises(AttributeError):
            setattr(bias, name, getattr(bias, name))
    cvs.clear()
    bias.sigma.clear()
    assert bias.sigma == _WIDTHS
    md = _driver(bias)
    frame = _frame()
    md.run(frame, 11)
    bias.last_cv().clear()
    bias.heights().clear()
    bias.centers()[0].clear()
    _check(bias.last_cv(), _A)
    _check(bias.centers(), [_A])
    _check(bias.heights(), [0.1])
    del bias
    gc.collect()
    md.run(frame, 0)
    _check(frame.meta["energy"], 0.1)


def test_constructor_rejects_bad_coordinates_and_parameters():
    for cvs in ([None], [object()], [atv.bias.DistanceCV(1, 2), (1, 2)]):
        with pytest.raises(TypeError):
            atv.bias.Metadynamics(cvs, 1, [1] * len(cvs), 1)
    with pytest.raises(ValueError, match="empty CV"):
        atv.bias.Metadynamics([], 1, [], 1)
    with pytest.raises(ValueError, match="sigma size"):
        atv.bias.Metadynamics(_cvs(), 1, [1], 1)
    for name, bad in (
        ("pace", 0),
        ("bias_factor", 0.9),
        ("height", np.inf),
        ("temperature", np.nan),
        ("sigma", [1, 0, 1]),
        ("sigma", [1, np.inf, 1]),
    ):
        args = {"cvs": _cvs(), "height": 1, "sigma": _WIDTHS, "temperature": 1}
        args[name] = bad
        with pytest.raises(ValueError, match=r"invalid parameters|sigma must"):
            atv.bias.Metadynamics(**args)


def test_run_split_preserves_trajectory_and_new_frame_resets():
    def trajectory(chunks):
        frame = _frame()
        frame["atoms"].insert("vx", np.array([0.5, -0.5, 0.2, -0.2]))
        frame["atoms"].insert("vz", np.array([0.3, 0.1, -0.1, -0.3]))
        bias = atv.bias.Metadynamics(_cvs(), 0.1, _WIDTHS, 1, pace=2)
        md = _driver(bias, dt=0.01)
        for steps in chunks:
            md.run(frame, steps)
        return frame, bias, md

    full, reference, _ = trajectory([7])
    split, bias, md = trajectory([2, 1, 0, 2, 2])
    assert reference.n_hills() == bias.n_hills() == 3
    assert bias.centers()[0] != bias.centers()[-1]
    _check(bias.centers(), reference.centers())
    _check(bias.heights(), reference.heights())
    _check(bias.last_cv(), reference.last_cv())
    _check(bias.last_bias_energy(), reference.last_bias_energy())
    for prefix in ("", "v", "f"):
        for axis in "xyz":
            _check(split["atoms"][prefix + axis], full["atoms"][prefix + axis])
    for key in ("energy", "stress"):
        _check(split.meta[key], full.meta[key])
    fresh = _frame()
    md.run(fresh, 2)
    assert bias.n_hills() == 0 and bias.heights() == bias.centers() == []
    _check(bias.last_bias_energy(), 0)
    md.run(fresh, 1)
    _check(bias.heights(), [0.1])


def test_run_distance_and_aligned_rmsd():
    # Uniform dilation gives RMSD = fractional dilation * radius of gyration.
    frame = _frame("metal")
    _place(frame, _B)
    rmsd = atv.bias.RmsdCV(frame)
    bias = atv.bias.Metadynamics([rmsd, atv.bias.DistanceCV(1, 2)], 0.1, [0.25, 0.5], 300, pace=1)
    md = _driver(bias, "metal")
    md.run(frame, 2)
    xyz = np.array([[0.0, 2, 0], [0, 0, 0], [2, 0, 0], [2, 0, 1]])
    centered = xyz - xyz.mean(axis=0)
    for axis, column in zip("xyz", (8 + xyz + 0.25 * centered).T, strict=True):
        frame["atoms"].insert(axis, column.copy())
    md.run(frame, 0)
    radius2 = 1 + 0.75 + 3 / 16
    energy = 0.1 * exp(-0.5 * (radius2 + 1))
    _check(bias.last_cv(), [0.25 * np.sqrt(radius2), 2.5])
    _check(bias.last_bias_energy(), energy)
    force = energy * centered
    force[0, 1] += 2 * energy
    force[1, 1] -= 2 * energy
    _check(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), force)
    virial = 1.25 * centered.T @ force
    _check(frame.meta["stress"], virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    with pytest.raises(ValueError, match="angstrom"):
        _driver(atv.bias.Metadynamics([rmsd], 1, [1], 1)).run(_frame(), 0)


def test_run_requires_top_level_md():
    bias = atv.bias.Metadynamics(_cvs(), 1, _WIDTHS, 1, pace=1)
    with pytest.raises(ValueError, match="top-level"):
        atv.Evaluate(units="lj").set_evaluator(bias).run(_frame())


def test_run_checks_launch_budget():
    bias = atv.bias.Metadynamics(_cvs(), 1, _WIDTHS, 1, pace=1)
    md = _driver(bias)
    frame = _frame()
    md.run(frame, 10)
    assert bias.n_hills() == 9
    with pytest.raises(OverflowError, match="hill storage"):
        md.run(frame, 2**62)
    with pytest.raises(OverflowError, match="production count"):
        md.run(frame, 2**63 - 1)
