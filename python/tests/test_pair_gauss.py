"""Short-range Gaussian wells on periodic frames."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

Gauss = atv.potentials.pair.Gauss


def _frame(xyz, types, charge=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    if types is not None:
        atoms.insert("type_id", np.array(types, dtype=np.uint64))
    if charge is not None:
        atoms.insert("charge", np.asarray(charge, dtype=float))
    frame["atoms"] = atoms
    return frame


def _evaluate(frame, pair):
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3)).set_evaluator(pair).run(frame)


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
# atom_style atomic, unit masses, zero velocities, coordinates and types below
# (one-based in the input). pair_style gauss 2.75, pair_coeff rows below,
# pair_modify mix as indicated, shift no/yes, tail no, neighbor 0.3 bin,
# thermo_modify norm no, run 0. Each row holds pe = epair for both shifts,
# then the common f by tag and vol * p{xx,yy,zz,xy,xz,yz}.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_gauss.npy")


@pytest.mark.parametrize(
    "row,mix,cross",
    [
        (0, "geometric", [1.1, 0.72, 1.5]),
        (1, "geometric", [1.1, 0.72, 3.25]),
        (2, "geometric", [-1.1, 0.72, 3.25]),
        (3, "geometric", [1.1, 1.43, 3.25]),
        (4, "geometric", [0.0, 0.72, 3.25]),
        (5, "geometric", None),
        (6, "arithmetic", None),
        (7, "sixthpower", None),
    ],
)
@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("charge", [None, [1, 2, -1, -2, 3, -3], [-2, 1, 3, 2, -3, -1]])
def test_periodic_gaussian_wells(row, mix, cross, shift, charge):
    energies, forces, virial = np.split(_PINS[row], [2, 20])
    coeffs = {(0, 0): [1.7, 0.49], (1, 1): [-0.85, 1.21, 2.375]}
    if cross is not None:
        coeffs[1, 0] = cross
    pair = Gauss(coeffs, cutoff=2.75, mix=mix, shift=shift)
    frame = _frame(
        [
            [0.25, 1.125, 1.75],
            [11.5, 1.75, 2.375],
            [1.5, 2.25, 1.375],
            [0.75, 3.25, 2.125],
            [11.125, 2.75, 1.25],
            [2.625, 1.5, 2.75],
        ],
        [0, 1, 0, 1, 0, 1],
        charge,
    )
    _evaluate(frame, pair)
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energies[int(shift)], rel=1e-8, abs=0)
    atoms = frame["atoms"]
    actual = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


def test_uniform_parameters_are_read_only():
    pair = Gauss(0, 0.5, 3, shift=True, special=[0, 0.25, 1])
    assert (pair.amplitude, pair.B, pair.default_cutoff, pair.cutoff) == (0, 0.5, 3, 3)
    assert pair.coeffs == {(0, 0): [0, 0.5]}
    assert (pair.mix, pair.shift, pair.special) == ("geometric", True, [0, 0.25, 1])
    for name in ("amplitude", "B", "coeffs", "default_cutoff", "mix", "shift", "special"):
        with pytest.raises(AttributeError):
            setattr(pair, name, getattr(pair, name))


def test_typed_parameters_preserve_input_wells():
    rows = {(0, 0): [1, 2], (1, 1): [-1, 1], (1, 0): [2, 1, 4]}
    pair = Gauss(rows, 3, mix="arithmetic")
    assert pair.amplitude is None and pair.B is None
    assert (pair.default_cutoff, pair.cutoff) == (3, 4)
    assert (pair.mix, pair.shift, pair.special) == ("arithmetic", False, [1, 1, 1])
    rows[1, 0][0] = 5
    pair.coeffs[0, 1][0] = 0
    assert pair.coeffs == {(0, 0): [1, 2], (1, 1): [-1, 1], (0, 1): [2, 1, 4]}


def test_registration_and_reach():
    pair = Gauss({(0, 0): [1, 2], (1, 1): [-1, 1], (1, 0): [2, 1, 4]}, 3)
    assert pair.cutoff == 4
    with pytest.raises(AttributeError):
        pair.cutoff = 3
    atv.md.MD(device="cpu", units="lj").set_evaluator(pair)
    atv.Evaluate(device="cpu", units="lj").set_evaluator(Gauss(amplitude=1, B=2, cutoff=3))


@pytest.mark.parametrize("radius", [None, 3.9])
def test_requires_coverage_without_skin(radius):
    pair = Gauss({(0, 0): [1, 2], (1, 1): [-1, 1], (0, 1): [2, 1, 4]}, 3)
    driver = atv.Evaluate(device="cpu", units="lj").set_evaluator(pair)
    if radius is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(radius, 0.3))
    with pytest.raises(RuntimeError, match="neighbor"):
        driver.run(_frame([[1, 1, 1], [2, 1, 1]], [0, 1]))


@pytest.mark.parametrize("types", [None, [0, 1]])
def test_table_requires_covered_types(types):
    with pytest.raises((ValueError, RuntimeError), match="type"):
        _evaluate(_frame([[1, 1, 1], [2, 1, 1]], types), Gauss({(0, 0): [1, 1]}, 3))


@pytest.mark.parametrize("rc", [1.5, 2.0, 2.5])
def test_explicit_pair_cutoff(rc):
    pair = Gauss({(0, 0): [1, 1], (1, 1): [2, 1], (1, 0): [3, 0.25, rc]}, 3)
    frame = _frame([[2, 2, 2], [4, 2, 2]], [0, 1])
    _evaluate(frame, pair)
    # At B r² = 1, U = -A/e and |F| = 2 B r A/e.
    value = 3 / np.e if rc > 2 else 0
    assert frame.meta["energy"] == pytest.approx(-value, rel=1e-12, abs=0)
    np.testing.assert_allclose(frame["atoms"]["fx"], [value, -value], rtol=1e-12, atol=0)
    for key in ("fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], 0)
    np.testing.assert_allclose(frame.meta["stress"], [-2 * value, 0, 0, 0, 0, 0], rtol=1e-12, atol=0)


@pytest.mark.parametrize("w", [0, 0.25, 1])
def test_bond_weight_scales_shifted_well(w):
    frame = _frame([[1, 1, 1], [2, 1, 1]], [0, 0])
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint64))
    frame["bonds"] = bonds
    _evaluate(frame, Gauss(2, 1, 2, shift=True, special=(w, 1, 1)))
    # U(1) - U(2) = 2 (exp(-4) - exp(-1)), dU/dr at 1 = 4/e.
    force = w * 4 / np.e
    assert frame.meta["energy"] == pytest.approx(w * 2 * (np.exp(-4) - 1 / np.e), rel=1e-12, abs=0)
    np.testing.assert_allclose(frame["atoms"]["fx"], [force, -force], rtol=1e-12, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], [-force, 0, 0, 0, 0, 0], rtol=1e-12, atol=0)
