"""Periodic MOF-FF bends and explicit endpoint terms on a local Frame."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4, units lj, full, p p p, charges zero.
# buck6d/coul/gauss/dsf smooth 3.2, widths .608, coefficients below.
# cosine/buck6d K 3 37, zero bonds 1-2-3, special_bonds lj 0 0 1 coul 0 0 1.
# run 0, norm no. pe, eangle, epair, gathered f, volume * pressure NULL angle pair.
_PINS = {
    "both": (
        4.164595265965403,
        4.901345052417739,
        -0.7367497864523355,
        [
            -0.0045043909371276225,
            -3.394709040161823,
            -0.30118014659121783,
            0.5950127259149114,
            6.62890143317565,
            0.2206399120989202,
            -0.5905083349777838,
            -3.234192393013827,
            0.08054023449229764,
        ],
        [
            -0.7330679789179615,
            -2.9101766674610965,
            -0.2862902858126366,
            -0.22369282108523295,
            0.43950295803049233,
            -0.1203874853609973,
        ],
    ),
    "bend": (
        4.901345052417739,
        4.901345052417739,
        0,
        [
            -1.1849180464571618,
            -3.3325820056607687,
            0.4443442674214353,
            0.5950127259149114,
            6.62890143317565,
            0.2206399120989202,
            0.5899053205422504,
            -3.2963194275148813,
            -0.6649841795203555,
        ],
        [
            2.0704144529421202,
            -2.9024107881484653,
            0.8319963352063432,
            -0.3712445280252372,
            -1.331117525249559,
            -0.027196933609415663,
        ],
    ),
    "endpoint": (
        -0.7367497864523355,
        0,
        -0.7367497864523355,
        [
            1.1804136555200342,
            -0.06212703450105443,
            -0.7455244140126531,
            0,
            0,
            0,
            -1.1804136555200342,
            0.06212703450105443,
            0.7455244140126531,
        ],
        [
            -2.8034824318600813,
            -0.007765879312631804,
            -1.1182866210189797,
            0.14755170694000427,
            1.7706204832800514,
            -0.09319055175158164,
        ],
    ),
    "switch": (
        -0.34800154659334204,
        0,
        -0.34800154659334204,
        [
            0.039758392757685175,
            -0.002092546987246588,
            -0.025110563846959057,
            0,
            0,
            0,
            -0.039758392757685175,
            0.002092546987246588,
            0.025110563846959057,
        ],
        [
            -0.0944261827995023,
            -0.0002615683734058235,
            -0.03766584577043859,
            0.004969799094710647,
            0.05963758913652776,
            -0.003138820480869882,
        ],
    ),
    "shift": (
        4.532986267112197,
        4.901345052417739,
        -0.3683587853055416,
        [
            -0.0045043909371276225,
            -3.394709040161823,
            -0.30118014659121783,
            0.5950127259149114,
            6.62890143317565,
            0.2206399120989202,
            -0.5905083349777838,
            -3.234192393013827,
            0.08054023449229764,
        ],
        [
            -0.7330679789179615,
            -2.9101766674610965,
            -0.2862902858126366,
            -0.22369282108523295,
            0.43950295803049233,
            -0.1203874853609973,
        ],
    ),
}

_XYZ = np.array([[9.125, 0.25, 1.25], [0.25, 9.75, 0.5], [1.5, 0.125, 9.75]])


def _frame(xyz=_XYZ, types=(0, 0, 1)):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    if types is not None:
        atoms.insert("type_id", np.array(types, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    return frame


def _term(case):
    diagonal = (71, 2.1, 5, 2, 3.2)
    mixed = (0, 3.061, 0, 4.521, 3.2) if case == "bend" else (1030, 3.061, 457.179, 4.521, 3.2)
    return atv.potentials.angle.CosineBuck6D(
        [0 if case in ("endpoint", "switch") else 2.75],
        [3],
        [np.deg2rad(37)],
        {(0, 0): diagonal, (1, 1): diagonal, (1, 0): mixed},
        smooth=0.75 if case == "switch" else 1,
        energy_shift=case == "shift",
    )


def _results(frame):
    forces = np.column_stack([np.asarray(frame["atoms"][key]) for key in ("fx", "fy", "fz")])
    return np.r_[
        frame.meta["energy"],
        frame.meta["energy_angle"],
        frame.meta["energy_pair"],
        forces.ravel(),
        frame.meta["stress"],
    ]


@pytest.mark.parametrize("case", _PINS)
@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_periodic_angle(driver, case):
    frame = _frame()
    run = driver(device="cpu", units="lj")
    run.set_neighbor(atv.neighbor.NeighborList(3.2, 0.3))
    run.set_evaluator(_term(case))
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)
    energy, angle, pair, forces, stress = _PINS[case]
    np.testing.assert_allclose(_results(frame), np.r_[energy, angle, pair, forces, stress], rtol=1e-8, atol=0)


def _evaluate(frame, term, pair=None, cutoff=3.2):
    run = atv.Evaluate(device="cpu", units="lj")
    if cutoff is not None:
        run.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    if pair is not None:
        run.set_evaluator(pair)
    run.set_evaluator(term)
    run.run(frame)
    return _results(frame)


@pytest.mark.parametrize("weight", [0, 1])
def test_evaluate_adds_only_the_requested_ordinary_dispersion(weight):
    frame = _frame()
    bonds = molpy.Block()
    for key, values in (("atomi", [0, 1]), ("atomj", [1, 2]), ("type_id", [0, 0])):
        bonds.insert(key, np.array(values, dtype=np.uint64))
    frame["bonds"] = bonds
    lj = atv.potentials.pair.LJCut(1, 1, 3.2, s12=0, s13=weight, energy_shift=False)
    observed = _evaluate(frame, _term("both"), lj)
    # Analytic 12-6 pair in the same image. The explicit 1-3 term survives both weights.
    d = np.array([-2.375, 0.125, 1.5])
    q = (d @ d) ** -3
    u = 4 * weight * q * (q - 1)
    h = 24 * weight * q * (2 * q - 1) * d / (d @ d)
    w = np.outer(d, h)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    energy, angle, pair, forces, stress = _PINS["both"]
    expected = np.r_[energy + u, angle, pair + u, forces + np.r_[h, np.zeros(3), -h], stress + w]
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=0)


def test_evaluate_translated_angle_in_skew_cell():
    # Translate the pin to the cell interior, keeping both legs unchanged.
    xyz = np.array([[3.875, 5.5, 5.75], [5.0, 5.0, 5.0], [6.25, 5.375, 4.25]])
    frame = _frame(xyz)
    frame.box = molpy.Box([[10.0, 1.0, 0.0], [0.0, 10.0, 1.0], [0.0, 0.0, 10.0]], pbc=[True] * 3)
    energy, angle, pair, forces, stress = _PINS["both"]
    np.testing.assert_allclose(
        _evaluate(frame, _term("both")), np.r_[energy, angle, pair, forces, stress], rtol=1e-8, atol=0
    )


def test_evaluate_regularizes_only_force_denominator():
    # For n=1, phase pi/2 the energy is 1 + sin(theta), g = -cos(theta) / h.
    dy = 0.0005
    frame = _frame(np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, dy, 0.0]]), types=(0, 0, 0))
    term = atv.potentials.angle.CosineBuck6D([1], [1], [np.pi / 2], {(0, 0): (0, 1, 0, 0, 3.2)})
    observed = _evaluate(frame, term)
    assert observed[1] == pytest.approx(1 + dy / np.hypot(1, dy), rel=1e-12, abs=0)
    assert observed[4] == pytest.approx(-dy / (0.001 * (1 + dy**2)), rel=1e-12, abs=0)
    np.testing.assert_array_equal(observed[5:12:3], 0)


@pytest.mark.parametrize("case", ["bend", "endpoint"])
def test_evaluate_gradient_in_smooth_interior(case):
    # Directional derivative complements the independent run-0 force pins.
    direction = np.array([[0.25, -0.5, 0.125], [0.0, 0.25, -0.5], [0.125, 0.5, -0.25]])

    def energy(step):
        return _evaluate(_frame(_XYZ + step * direction), _term(case))[0]

    h = 1e-4
    slope = (energy(-2 * h) - 8 * energy(-h) + 8 * energy(h) - energy(2 * h)) / (12 * h)
    assert slope == pytest.approx(-np.dot(_PINS[case][3], direction.ravel()), rel=1e-8, abs=0)


@pytest.mark.parametrize("cutoff", [None, 3.1])
def test_evaluate_requires_neighbor_coverage(cutoff):
    with pytest.raises(RuntimeError, match=r"neighbor|Neighbor|cutoff"):
        _evaluate(_frame(), _term("both"), cutoff=cutoff)


@pytest.mark.parametrize("types", [None, (0, 0, 2)])
def test_evaluate_requires_endpoint_types(types):
    with pytest.raises((RuntimeError, ValueError), match="type"):
        _evaluate(_frame(types=types), _term("both"))


@pytest.mark.parametrize("row", [1, 2])
def test_evaluate_rejects_collapsed_geometry(row):
    xyz = _XYZ.copy()
    xyz[row] = xyz[0]
    with pytest.raises(RuntimeError, match=r"leg|coincident"):
        _evaluate(_frame(xyz), _term("both"))


def test_constructor_preserves_inputs():
    term = _term("switch")
    assert term.K == [0] and term.n == [3] and term.phase == [np.deg2rad(37)]
    assert term.coeffs[1, 0] == [1030, 3.061, 457.179, 4.521, 3.2]
    assert term.smooth == 0.75 and not term.energy_shift and term.cutoff == 3.2
    with pytest.raises(AttributeError):
        term.smooth = 1


@pytest.mark.parametrize(
    "row", [(1, 0, 1, 1, 1), (1, 1, 1, -1, 1), (1, 1, 1, 1, 0), (np.nan, 1, 1, 1, 1), (1, 1, np.inf, 1, 1)]
)
def test_constructor_rejects_invalid_endpoint_row(row):
    with pytest.raises(ValueError, match="finite rows"):
        atv.potentials.angle.CosineBuck6D([1], [1], [0], {(0, 0): row})


def test_constructor_rejects_duplicate_unordered_pair():
    row = (1, 1, 1, 1, 1)
    with pytest.raises(ValueError, match="unordered"):
        atv.potentials.angle.CosineBuck6D([1], [1], [0], {(0, 0): row, (1, 1): row, (0, 1): row, (1, 0): row})
