"""Public one-site concentration-dependent alloy evaluation."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

TEXT = (Path(__file__).resolve().parents[2] / "tests/data/synthetic.cdeam").read_text()
MAPPING = {26: "Fe", 24: "Cr"}
XYZ = np.array(
    [
        [1.1, 7.1, 8.2],
        [4.25, 7.84, 8.82],
        [14.64, 6.31, 8.58],
        [1.42, 9.42, 9.61],
        [1.92, 7.62, 5.68],
    ]
)


def _frame(numbers, reverse=False):
    f = molpy.Frame()
    f.box = molpy.Box.cube(16)
    f.meta["units_style"] = "metal"
    b = molpy.Block()
    idx = np.arange(5)
    if reverse:
        idx = idx[::-1]
    for key, col in zip("xyz", XYZ.T, strict=True):
        b.insert(key, col[idx].copy())
        b.insert("v" + key, np.zeros(5))
    b.insert("tag", np.arange(1, 6, dtype=np.int32)[idx].copy())
    if numbers is not None:
        b.insert("atomic_number", np.array(numbers, dtype=np.uint64)[idx].copy())
    iron = np.array(numbers if numbers is not None else [26] * 5)[idx] == 26
    b.insert("mass", np.where(iron, 55.845, 51.996))
    b.insert("type_id", np.where(iron, int(reverse), int(not reverse)).astype(np.uint64))
    f["atoms"] = b
    return f


# LAMMPS 22 Jul 2025 update 4, units metal, _frame(), pair_style eam/cd,
# pair_coeff * * synthetic.cdeam Fe Cr, neighbor 0.3 bin, run 0.
# pe = evdwl, gather_atoms('f') by ID and pressure NULL pair * volume / 1.6021765e6.
@pytest.mark.parametrize(
    "numbers,energy,forces,stress",
    [
        (
            [26, 24, 24, 26, 24],
            -1.159003934821261,
            [
                0.15757648165941499,
                -0.11514207879617674,
                -0.028005940090884557,
                -0.3098025709265595,
                0.05387521350839229,
                -0.1288432535012412,
                0.10983215878732872,
                0.14624747509121577,
                -0.050175250997668494,
                0.056958032785436236,
                -0.13658792229482902,
                -0.15867215382672134,
                -0.014564102305620486,
                0.0516073124913977,
                0.3656965984165156,
            ],
            [
                -1.23978120243476,
                -0.36571602455432667,
                -1.24423257745518,
                -0.19145200506435456,
                -0.03332900959765325,
                -0.2336627250041653,
            ],
        ),
        (
            [24, 26, 24, 26, 26],
            -1.2972894592927977,
            [
                0.2757410581810656,
                0.06730122755296838,
                0.010176747611705918,
                -0.39354757865778883,
                0.034846793574216925,
                -0.1705191121423792,
                0.08690705691651282,
                0.1391805037823844,
                -0.03541511883028868,
                0.028674709165441598,
                -0.27661288870004974,
                -0.2266860325577928,
                0.0022247543947688103,
                0.03528436379048007,
                0.42244351591875473,
            ],
            [
                -1.4424660272500045,
                -0.7075600033562293,
                -1.5033645607055346,
                -0.29219958562170484,
                -0.17614985829109941,
                -0.40444716636575945,
            ],
        ),
    ],
)
@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@needs_neighbor
def test_run_concentration_weights(numbers, energy, forces, stress, md):
    p = atv.potentials.EAM(TEXT, MAPPING, format="cdeam")
    assert p.neighbor_cutoff == 5.5
    assert p.device == "cpu"
    if md:
        driver = atv.md.MD(device="cpu", units="metal")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    else:
        driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(p.neighbor_cutoff, 0.3))
    driver.set_evaluator(p)
    for reverse in (False, True):
        f = _frame(numbers, reverse)
        for _ in range(2):
            if md:
                driver.run(f, 0)
            else:
                driver.run(f)
            for key in ("energy", "energy_pair"):
                assert f.meta[key] == pytest.approx(energy, abs=0, rel=1e-8)
            atoms = f["atoms"]
            actual = np.column_stack([atoms["f" + k] for k in "xyz"])
            np.testing.assert_allclose(actual[np.argsort(atoms["tag"])].ravel(), forces, rtol=1e-8, atol=0)
            np.testing.assert_allclose(f.meta["stress"], stress, rtol=1e-8, atol=0)


@pytest.mark.parametrize("trailer", ["", "-1 1", "1 2", "2 0 nan 1", "0 1 extra", "1.5 1 2", "0 1 2"])
def test_constructor_rejects_invalid_polynomial(trailer):
    with pytest.raises(ValueError, match=r"degree|polynomial"):
        atv.potentials.EAM(TEXT.rsplit("\n", 2)[0] + "\n" + trailer, MAPPING, "cdeam")


@pytest.mark.parametrize("mapping", [{26: "Fe"}, {24: "Cr"}, {26: "Fe", 24: "Fe"}])
def test_constructor_requires_both_distinct_labels(mapping):
    with pytest.raises(ValueError, match="labels"):
        atv.potentials.EAM(TEXT, mapping, "cdeam")


@needs_neighbor
@pytest.mark.parametrize("numbers", [None, [26, 24, 24, 26, 14]])
def test_evaluate_requires_mapped_species(numbers):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5.5, 0.3))
    driver.set_evaluator(atv.potentials.EAM(TEXT, MAPPING, "cdeam"))
    with pytest.raises((RuntimeError, ValueError, IndexError), match="atomic_number"):
        driver.run(_frame(numbers))


@needs_neighbor
@pytest.mark.parametrize("cutoff", [None, 5.4])
def test_evaluate_requires_covering_list(cutoff):
    driver = atv.Evaluate(units="metal")
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    driver.set_evaluator(atv.potentials.EAM(TEXT, MAPPING, "cdeam"))
    with pytest.raises(RuntimeError, match=r"neighbor|Neighbor|cutoff"):
        driver.run(_frame([26] * 5))


@needs_neighbor
def test_evaluate_requires_metal():
    f = _frame([26] * 5)
    f.meta["units_style"] = "real"
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5.5, 0.3))
    driver.set_evaluator(atv.potentials.EAM(TEXT, MAPPING, "cdeam"))
    with pytest.raises(ValueError, match="metal"):
        driver.run(f)
