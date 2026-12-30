"""Modified Tersoff through Evaluate in metal units."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# Kumagai et al., Comput. Mater. Sci. 39, 457 (2007), Si.tersoff.mod.
SI = """# UNITS: metal
Si Si Si 1 2.3890327 -.365 1 1 1.345797 121.00047 3.0 0.3 3.2300135
3281.5905 .93810551 0.20173476 730418.72 1000000 1 26
"""
CUBIC = "Si Si Si 3 0.82 -0.21 1.37 1 1.345797 121.00047 3.0 0.3 3.2300135 3281.5905 0.83 0.26 3.7 1.8 0.65 4.5"
XYZ = [[0.35, 4.2, 4.5], [10.04, 4.44, 4.21], [1.03, 7.03, 4.92], [1.28, 3.51, 7.41], [2.46, 4.28, 3.29]]

# LAMMPS 22 Jul 2025 (2025.7.22.4.0), metal, p p p, 12 Å cube, newton on,
# pair_style tersoff/mod, pair_coeff * * <table> Si, neighbor 0.3 bin,
# run 0 pre yes post no. pe = epair, gather_atoms f by tag, compute pressure
# NULL pair vector times volume / 1602176.5, xx yy zz xy xz yz in eV.
PIN = (
    -6.15780133162746,
        [2.643017426442949, 5.144907776171684, 2.7301366826637836,
         0.22924876515858017, -0.05947363926555055, -0.38932500219225125,
         -1.4025547711576993, -5.205707460170497, -0.6297679946746015,
         -0.5581885411430657, 0.38412015387191967, -1.6629343574504525,
         -0.9115228793007637, -0.26384683060755676, -0.04810932834647841],
        [-3.9257305104912175, -15.03257643832646, -4.932525000009156,
         -3.6019820356935757, -1.1769411165546189, -0.7321054650821691],
)  # fmt: skip


def _frame(points):
    xyz = np.array(points, dtype=float)
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for k, c in zip("xyz", xyz.T, strict=True):
        atoms.insert(k, c.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("atomic_number", np.full(len(xyz), 14, dtype=np.uint64))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_run_retains_evaluator_and_matches_reference():
    frame = _frame(XYZ)
    term = atv.potentials.TersoffModified(CUBIC, {14: "Si"})
    assert term.neighbor_cutoff == 3.3
    assert term.device == "cpu"
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    del term
    gc.collect()
    driver.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + key] for key in "xyz"])[np.argsort(atoms["tag"])]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_pair"], forces.ravel(), frame.meta["stress"]]
    energy, forces, virial = PIN
    np.testing.assert_allclose(actual, np.r_[energy, energy, forces, virial], rtol=1e-8, atol=0)


@pytest.mark.parametrize("cutoff", [None, 3.2])
def test_run_requires_covering_neighbor_list(cutoff):
    driver = atv.Evaluate(units="metal")
    if cutoff:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.set_evaluator(atv.potentials.TersoffModified(SI, {14: "Si"})).run(_frame(XYZ))


def test_run_requires_metal_units():
    frame = _frame(XYZ)
    frame.meta["units_style"] = "real"
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(3.3, 0.3))
    with pytest.raises(ValueError, match="metal"):
        driver.set_evaluator(atv.potentials.TersoffModified(SI, {14: "Si"})).run(frame)


def test_run_requires_mapped_species():
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(3.3, 0.3))
    with pytest.raises(ValueError, match="atomic_number"):
        driver.set_evaluator(atv.potentials.TersoffModified(SI, {6: "Si"})).run(_frame(XYZ))


@pytest.mark.parametrize("r, shift", [(0, 0.2), (2, -2)])
def test_run_requires_positive_distances(r, shift):
    term = atv.potentials.TersoffModified(SI, {14: "Si"}, shift=shift)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    with pytest.raises(ValueError, match="positive"):
        driver.set_evaluator(term).run(_frame([[4, 4, 4], [4 + r, 4, 4]]))
