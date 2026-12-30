"""LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, f f f, box [0,32)^3.

coul/msm 10, pair_modify table 0, dielectric 14.399645/14.399645478487878,
neighbor 1 bin, msm 1e-5, explicit mesh and order, cutoff/adjust no,
pressure/scalar no. The table holds run 0 pe, forces by tag (zero padding
to six sites), then pxx pyy pzz pxy pxz pyz times volume / 1.6021765e6.
Each order has the two translations and the axial pair. Four pairs cross
the split and approach opposite faces. The last row uses unequal meshes.
"""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_KSPACE")

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/multilevel_summation.npy")
_IONS = np.array(
    [
        (1, 2.125, 7.375, 6.25),
        (-1, 5.25, 8.5, 7.625),
        (0.75, 12.375, 10.125, 11.75),
        (-0.75, 17.125, 12.75, 8.875),
        (0.5, 21.5, 19.625, 14.25),
        (-0.5, 25.625, 23.125, 21.375),
    ]
)
_LINE = np.array([(1, 12.25, 16, 16), (-1, 18.75, 16, 16)])


def _frame(rows=_IONS, shift=(0.0, 0.0, 0.0), *, charge=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(32.0, pbc=[False] * 3)
    atoms = molpy.Block()
    for name, values in zip("xyz", (rows[:, 1:] + shift).T, strict=True):
        atoms.insert(name, values[::-1].copy())
    if charge:
        atoms.insert("charge", rows[::-1, 0].copy())
    n = len(rows)
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", np.arange(n, 0, -1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def _driver(order=6, mesh=(16, 16, 16), *, reach=10.0):
    driver = atv.Evaluate(device="cpu", units="metal")
    if reach is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(reach, 1.0))
    driver.set_evaluator(atv.longrange.MultilevelSummation(10.0, mesh, order=order))
    return driver


def _check(driver, frame, row):
    driver.run(frame)
    atoms = frame["atoms"]
    tags = np.argsort(atoms["tag"])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[tags]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_pair"], forces.ravel(), frame.meta["stress"]]
    pin = _PINS[row]
    expected = np.r_[pin[0], pin[: 1 + forces.size], pin[-6:]]
    if row < 12 and row % 3 == 2:
        # Reflection through y=16 and z=16 kills transverse forces and shear.
        zeros = [3, 4, 6, 7, 11, 12, 13]
        np.testing.assert_allclose(actual[zeros], 0.0, rtol=0, atol=1e-12)
        actual = np.delete(actual, zeros)
        expected = np.delete(expected, zeros)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


@needs_neighbor
@pytest.mark.parametrize("row,order,n", [(0, 4, 8), (3, 6, 16), (6, 8, 8), (9, 10, 8)])
def test_run_open_mesh(row, order, n):
    driver = _driver(order, (n,) * 3)
    _check(driver, _frame(), row)
    _check(driver, _frame(shift=(0.375, -0.625, 0.875)), row + 1)
    _check(driver, _frame(_LINE), row + 2)


@needs_neighbor
@pytest.mark.parametrize("index,distance", list(enumerate((5.999, 6.0, 6.001, 30.0))))
def test_run_near_faces(index, distance):
    rows = np.array([[1, 0.125, 5.25, 31.875], [-1, 0.125 + distance, 11.65, 27.075]])
    _check(_driver(), _frame(rows), 12 + index)


@needs_neighbor
def test_run_unequal_mesh():
    _check(_driver(mesh=(8, 16, 4)), _frame(), 16)


@needs_neighbor
def test_run_one_interval_axis():
    frame = _frame(np.array([[1.0, 0, 0, 0], [-1.0, 16, 0, 0]]))
    _driver(order=4, mesh=(1, 4, 4)).run(frame)
    # Cubic grid charges (1, 7, -9, 1)/16 stay on the same x nodes at all levels.
    # The fixed offset bound floor(20/32) = 0 leaves only the top grid at
    # distance 32. Its kernel is G_40(32), while distances 64 and 96 are bare.
    # LAMMPS 2025.7.22.4.0, settings above, mesh 1 4 4 order 4, pe = -2.1173277148122263 eV.
    u = 32 / 40
    g40 = (15 - 10 * u**2 + 3 * u**4) / (8 * 40)
    g0 = 15 / (8 * 10)
    energy = (66 * g0 - 65 * g40 - 2 / 64 + 1 / 96) / 256 - g0
    assert frame.meta["energy"] == pytest.approx(14.399645478487878 * energy, rel=1e-12, abs=0)


def test_parameters():
    term = atv.longrange.MultilevelSummation(10.0, (8, 16, 4))
    assert term.cutoff == 10.0 and tuple(term.mesh) == (8, 16, 4) and term.order == 10
    for key in ("order", "cutoff", "mesh"):
        with pytest.raises(AttributeError):
            setattr(term, key, getattr(term, key))


@needs_neighbor
@pytest.mark.parametrize("mask", range(1, 8))
def test_run_rejects_periodic_axes(mask):
    frame = _frame()
    frame.box = molpy.Box.cube(32.0, pbc=[bool(mask & (1 << axis)) for axis in range(3)])
    with pytest.raises((ValueError, RuntimeError), match=r"open|periodic"):
        _driver().run(frame)


@pytest.mark.parametrize("reach", [None, pytest.param(9.0, marks=needs_neighbor)])
def test_run_requires_coverage(reach):
    with pytest.raises((ValueError, RuntimeError), match=r"NeighborList|cutoff"):
        _driver(reach=reach).run(_frame())


@needs_neighbor
def test_run_requires_charge():
    with pytest.raises((ValueError, RuntimeError), match="charge"):
        _driver().run(_frame(charge=False))


@needs_neighbor
@pytest.mark.parametrize("delta", [1.1e-5, np.inf, np.nan])
def test_run_rejects_invalid_charge(delta):
    rows = _IONS.copy()
    rows[0, 0] += delta
    with pytest.raises((ValueError, RuntimeError), match=r"charge|neutral|finite"):
        _driver().run(_frame(rows))


@needs_neighbor
@pytest.mark.parametrize("x", [-0.1, 32.0, np.nan])
def test_run_rejects_invalid_coordinates(x):
    rows = _IONS.copy()
    rows[0, 1] = x
    with pytest.raises((ValueError, RuntimeError), match=r"box|finite|outside"):
        _driver().run(_frame(rows))


@needs_neighbor
@pytest.mark.parametrize(
    "box",
    [
        molpy.Box.cube(32.0, origin=[1.0, 0.0, 0.0], pbc=[False] * 3),
        molpy.Box.from_lengths_tilts([32.0] * 3, [0.5, 0.0, 0.0], pbc=[False] * 3),
    ],
)
def test_run_rejects_shifted_or_tilted_box(box):
    frame = _frame()
    frame.box = box
    with pytest.raises((ValueError, RuntimeError), match=r"origin|orthorhombic"):
        _driver().run(frame)
