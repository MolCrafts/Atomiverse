"""Modified Tersoff through Evaluate and local MD in metal units."""

import gc
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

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
PINS = {
    "Kumagai5": (SI, XYZ, -7.179335582043156,
        [2.582378226319207, 5.468632921180413, 2.451028158597785,
         0.8510532050421817, -0.0956527304836935, -0.13603798001979348,
         -1.416632947190744, -5.739040016228717, -0.7989988502394245,
         -0.6462185542908601, 0.47404312840990687, -2.0033285101671647,
         -1.3705799298797852, -0.10798330287790969, 0.48733718182859764],
        [-6.422150215273995, -16.60016832407642, -6.715492457493873,
         -3.468574063269372, -1.063885545114208, -0.8725322148206899]),
    "Kumagai3": (SI, XYZ[:3], -4.6485418971815395,
        [0.4350261967003368, 7.046904560499991, 0.872790667192874,
         1.11786016290971, -0.22257964633508148, 0.12805821558156533,
         -1.5528863596100462, -6.82432491416491, -1.0008488827744393],
        [-3.6382197008562613, -19.36625862220712, -0.4574934132839186,
         -4.126381958598099, -0.9763917182800347, -2.8016683665120876]),
    "cubic5": (CUBIC, XYZ, -6.15780133162746,
        [2.643017426442949, 5.144907776171684, 2.7301366826637836,
         0.22924876515858017, -0.05947363926555055, -0.38932500219225125,
         -1.4025547711576993, -5.205707460170497, -0.6297679946746015,
         -0.5581885411430657, 0.38412015387191967, -1.6629343574504525,
         -0.9115228793007637, -0.26384683060755676, -0.04810932834647841],
        [-3.9257305104912175, -15.03257643832646, -4.932525000009156,
         -3.6019820356935757, -1.1769411165546189, -0.7321054650821691]),
    "switch": (SI, [[1,4,4],[4.08,4,4]], -0.37273386164757394,
        [5.708727525748747, 0, 0,
         -5.708727525748747, 0, 0],
        [-17.582880779306144, 0, 0,
         0, 0, 0]),
    "outside": (SI, [[1,4,4],[4.4,4,4]], 0,
        [0, 0, 0,
         0, 0, 0],
        [0, 0, 0,
         0, 0, 0]),
}  # fmt: skip


def _frame(points, box=(12, 12, 12), z=14):
    xyz = np.array(points, dtype=float)
    frame = molpy.Frame()
    frame.box = molpy.Box.ortho(list(box))
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for k, c in zip("xyz", xyz.T, strict=True):
        atoms.insert(k, c.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("atomic_number", np.full(len(xyz), z, dtype=np.uint64))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def _evaluate(text, points, md, box=(12, 12, 12), z=14, cutoff=3.3):
    label, mass = {6: ("C", 12.011), 14: ("Si", 28.0855)}[z]
    frame = _frame(points, box, z)
    if md:
        for k in ("vx", "vy", "vz"):
            frame["atoms"].insert(k, np.zeros(len(points)))
        frame["atoms"].insert("mass", np.full(len(points), mass))
        driver = atv.md.MD(device="cpu", units="metal")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    else:
        driver = atv.Evaluate(units="metal")
    term = atv.potentials.TersoffModified(text, {z: label})
    assert term.neighbor_cutoff == cutoff
    assert term.device == "cpu"
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    del term
    gc.collect()
    if md:
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    f = np.column_stack([atoms["f" + key] for key in "xyz"])[np.argsort(atoms["tag"])]
    return np.r_[frame.meta["energy"], frame.meta["energy_pair"], f.ravel(), frame.meta["stress"]]


@pytest.mark.parametrize("case", PINS)
@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
def test_run_retains_evaluator_and_matches_reference(case, md):
    text, points, energy, forces, virial = PINS[case]
    actual = _evaluate(text, points, md)
    expected = np.r_[energy, energy, forces, virial]
    nonzero = expected != 0
    np.testing.assert_array_equal(actual[~nonzero], 0)
    np.testing.assert_allclose(actual[nonzero], expected[nonzero], rtol=1e-8, atol=0)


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


# LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0), metal, atomic, p p p,
# 12 x 13 x 14 angstrom, newton on, neighbor 0.3 bin, run 0 post no.
# Each record stores Z, tersoff/mod or tersoff/mod/c coefficients, pe,
# compute pair epair, pressure NULL pair * volume / 1602176.5 and
# (xyz, gather_atoms f) in tag order. The Si table is Si.tersoff.modc.
def _offset_cases():
    values = iter(np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/tersoff_mod_c.npy"))
    for _ in range(int(next(values))):
        z, width = int(next(values)), int(next(values))
        coeff = [float(next(values)) for _ in range(width)]
        reference = [next(values) for _ in range(8)]
        n, columns = int(next(values)), int(next(values))
        atoms = np.array([next(values) for _ in range(n * columns)]).reshape(n, columns)
        label = {6: "C", 14: "Si"}[z]
        text = (label + " ") * 3 + " ".join(map(str, coeff))
        yield z, text, coeff[7] + coeff[8], atoms[:, :3], np.r_[reference[:2], atoms[:, 3:].ravel(), reference[2:]]
    assert next(values, None) is None


@pytest.mark.parametrize("z,text,cutoff,points,expected", list(_offset_cases()))
@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
def test_run_signed_repulsive_offset(z, text, cutoff, points, expected, md):
    actual = _evaluate(text, points, md, (12, 13, 14), z, cutoff)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
    if len(text.split()) == 20:
        zero = _evaluate(text + " 0", points, md, (12, 13, 14), z, cutoff)
        np.testing.assert_array_equal(zero, actual)
