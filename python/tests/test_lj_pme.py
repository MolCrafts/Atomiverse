"""Local dispersion PPPM registration and native argument validation."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE")

from atomiverse._binding import _cpp


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"])
def device(request):
    return request.param


def _frame(typed=True):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    for key, value in zip("xyz", [3.4, 2.2, 2.1], strict=True):
        atoms.insert(key, np.array([2.0, value]))
        atoms.insert("v" + key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    if typed:
        atoms.insert("type_id", np.array([0, 1], dtype=np.uint64))
    f["atoms"] = atoms
    return f


ROWS = [atv.potentials.pair.LJTypeCoeff(0, 0, 1, 1), atv.potentials.pair.LJTypeCoeff(1, 1, 2, 1.25)]


def _pair(rows=ROWS, **kwargs):
    return atv.longrange.PairLJPME(rows, 4, 0.67, (12, 12, 12), **kwargs)


def _energy(device, pair):
    f = _frame()
    driver = atv.Evaluate(device=device, units="lj").set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    driver.set_evaluator(pair).run(f)
    return f.meta["energy"]


def test_set_evaluator_defaults_and_split(device):
    full = _energy(device, _pair())
    assert full == pytest.approx(
        _energy(
            device,
            _pair(order=5, mix=atv.longrange.LJMix.geometric, part=atv.longrange.LJPart.full, special=(1, 1, 1)),
        ),
        abs=1e-12,
    )
    real = _energy(device, _pair(part=atv.longrange.LJPart.real))
    reciprocal = _energy(device, _pair(part=atv.longrange.LJPart.reciprocal))
    assert real != 0 and reciprocal != 0
    assert full == pytest.approx(real + reciprocal, abs=1e-12)


def test_set_evaluator_cross_overrides_both_rules(device):
    rows = [*ROWS, atv.potentials.pair.LJTypeCoeff(1, 0, 0.6, 1.2)]
    assert _energy(device, _pair()) != pytest.approx(_energy(device, _pair(mix=atv.longrange.LJMix.arithmetic)))
    assert _energy(device, _pair(rows)) == pytest.approx(
        _energy(device, _pair(rows, mix=atv.longrange.LJMix.arithmetic)), abs=1e-12
    )


@needs("ATV_BUILD_MD")
def test_set_evaluator_independent_drivers_without_charge(device):
    pair = _pair()
    md = atv.md.MD(device=device, units="lj", dt=1e-5).set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    md.set_evaluator(pair).set_thermo(1, keywords=["pe", "press"])
    f = _frame()
    md.run(f, 0)
    assert np.any(np.asarray(f.meta["stress"]) != 0)
    assert f.meta["energy"] == pytest.approx(_energy(device, pair), abs=1e-12)
    md.run(f, 1)
    assert np.isfinite(f.meta["energy"])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"order": 8}, "order"),
        ({"special": (0, 0, 1.1)}, "special"),
        ({"rows": [atv.potentials.pair.LJTypeCoeff(0, 0, 1, 1, 3)]}, "common cutoff"),
    ],
)
def test_set_evaluator_rejects_invalid_arguments(device, kwargs, message):
    with pytest.raises(ValueError, match=message):
        atv.Evaluate(device=device).set_evaluator(_pair(**kwargs))


def test_set_evaluator_rejects_short_mesh(device):
    with pytest.raises(ValueError, match="mesh"):
        atv.Evaluate(device=device).set_evaluator(atv.longrange.PairLJPME(ROWS, 4, 0.67, (4, 12, 12)))


def test_run_requires_types_and_diagonals(device):
    with pytest.raises(ValueError if device == "cuda" else RuntimeError, match="type"):
        atv.Evaluate(device=device, units="lj").set_neighbor(atv.neighbor.NeighborList(4, 0.3)).set_evaluator(
            _pair()
        ).run(_frame(False))
    with pytest.raises(ValueError, match="diagonal"):
        _energy(device, _pair(ROWS[:1]))


def test_run_requires_neighbors(device):
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(device=device, units="lj").set_evaluator(_pair()).run(_frame())


# LAMMPS 22 Jul 2025, metal, atom_style charge (q=0), periodic prism,
# lj/long/coul/long long off 10, table/disp 0, shift/tail no, ewald/disp
# 1e-12, gewald and gewald/disp 0.32. Direct force thresholds 1e-15 and
# 1e-20 agree to 1e-13 relative. The latter supplies run 0 pe, tag-ordered
# fxyz and (pxx,pyy,pzz,pxy,pxz,pyz)*V/1.6021765e6 in eV. Axes are cell,
# part (pair or kspace compute disabled for the splits), mixing, observable.
# For the explicit cross use 1.5 G - 0.5 (D0 + D1), G geometric and Di
# geometric with only epsilon_i nonzero. This scales only unlike terms
# because ewald/disp reconstructs cross coefficients from diagonal rows.
_CELLS = [
    [24, 25, 26, 3.4, -2, 1.5],
    [24, 25, 26, -2.3, 2.1, -1.4],
    [24.24, 25, 26, 3.434, -2.02, 1.5],
    [24, 25, 26, 0, 0, 0],
]
_SITES = np.array([[0.12, 0.92, 0.94], [0.21, 0.07, 0.01], [0.02, 0.02, 0.10], [0.96, 0.87, 0.03]])
_PIN = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/lj_pme_triclinic.npy")


def _prism(cell, sites=_SITES):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts(cell[:3], cell[3:])
    atoms = molpy.Block()
    for k, col in zip("xyz", np.asarray(frame.box.matrix) @ sites.T, strict=True):
        atoms.insert(k, col.copy())
        atoms.insert("v" + k, np.zeros(len(sites)))
    atoms.insert("type_id", np.arange(len(sites), dtype=np.uint64) % 2)
    atoms.insert("tag", np.arange(1, len(sites) + 1, dtype=np.int32))
    atoms.insert("mass", np.full(len(sites), 39.948))
    frame["atoms"] = atoms
    return frame


def _observables(frame):
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    return np.r_[frame.meta["energy"], forces.ravel(), frame.meta["stress"]]


def _dispersion(mix="geometric", cross=False, part="full"):
    row = atv.potentials.pair.LJTypeCoeff
    rows = [row(0, 0, 0.01, 3.2), row(1, 1, 0.0144, 3.6125)]
    if cross:
        rows.append(row(0, 1, 0.018, 3.4))
    return atv.longrange.PairLJPME(
        rows,
        10.0,
        0.32,
        (160,) * 3,
        order=7,
        mix=getattr(atv.longrange.LJMix, mix),
        part=getattr(atv.longrange.LJPart, part),
    )


@needs("ATV_BUILD_MD")
@pytest.mark.parametrize("part", ["real", "reciprocal", "full"])
@pytest.mark.parametrize(
    "mix,cross,index",
    [("geometric", False, 0), ("arithmetic", False, 1), ("geometric", True, 2), ("arithmetic", True, 2)],
)
def test_run_triclinic_dispersion(part, mix, cross, index):
    driver = atv.Evaluate(device="cpu", units="metal").set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
    driver.set_evaluator(_dispersion(mix, cross, part))
    frame = _prism(_CELLS[0])
    driver.run(frame)
    split = ["real", "reciprocal", "full"].index(part)
    np.testing.assert_allclose(_observables(frame), _PIN[0, split, index], rtol=1e-8, atol=0)


@needs("ATV_BUILD_MD")
def test_run_reverses_shear_and_wraps_lattice_translation():
    driver = atv.Evaluate(device="cpu", units="metal").set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
    driver.set_evaluator(_dispersion())
    for index in (3, 0, 1, 0):
        sites = _SITES.copy()
        sites[0] += [1, -1, 1]
        frame = _prism(_CELLS[index], sites)
        driver.run(frame)
        np.testing.assert_allclose(_observables(frame), _PIN[index, 2, 0], rtol=1e-8, atol=0)
        if index == 3:
            # LAMMPS 22 Jul 2025, same geometric input, block region,
            # pppm/disp 1e-8, mesh/disp 96³, order/disp 7, run 0 pe.
            assert frame.meta["energy"] == pytest.approx(-0.025394193723641878, rel=1e-8, abs=0)


@needs("ATV_BUILD_MD")
def test_run_single_site_respects_reflection_in_xy():
    frame = _prism([24, 25, 26, 3.4, 0, 0], _SITES[:1])
    driver = atv.Evaluate(device="cpu", units="metal").set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
    driver.set_evaluator(_dispersion()).run(frame)
    values = _observables(frame)
    # Same direct sum as above. Inversion and z reflection give exact zeros.
    np.testing.assert_allclose(values[[1, 2, 3, 8, 9]], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        values[[0, 4, 5, 6, 7]],
        [
            -7.46569463009987e-7,
            -1.7979907497376452e-6,
            -1.4295606621355088e-6,
            -1.2518653664597703e-6,
            -7.197612194058394e-8,
        ],
        rtol=1e-8,
        atol=0,
    )


@needs("ATV_BUILD_MD")
@pytest.mark.parametrize("chunks", [(2,), (1, 1)])
def test_run_deforming_triclinic_md(chunks):
    frame = _prism(_CELLS[0])
    # A short step keeps the two Verlet drifts below the position roundoff.
    dt = 1e-9
    md = atv.md.MD(device="cpu", units="metal", dt=dt).set_neighbor(atv.neighbor.NeighborList(10.0, 1.0))
    md.set_evaluator(_dispersion()).set_thermo(1, keywords=["pe", "press"])
    md.set_deform("erate", 0.005 / dt, dt, 0)
    for steps in chunks:
        md.run(frame, steps)
    expected = np.array([[24.24, 3.434, -2.02], [0, 25, 1.5], [0, 0, 26]])
    np.testing.assert_allclose(frame.box.matrix, expected, rtol=1e-13, atol=0)
    atoms = frame["atoms"]
    xyz = np.stack([atoms[k] for k in "xyz"])[:, np.argsort(atoms["tag"])]
    np.testing.assert_allclose(xyz, expected @ _SITES.T, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(_observables(frame), _PIN[2, 2, 0], rtol=1e-8, atol=0)
