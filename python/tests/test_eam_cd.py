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
XYZ = np.array([[1.0, 2.0, 3.0], [14.5, 2.0, 3.0], [8.0, 10.0, 11.0]])


def _frame(numbers):
    f = molpy.Frame()
    f.box = molpy.Box.cube(16)
    f.meta["units_style"] = "metal"
    b = molpy.Block()
    for key, col in zip("xyz", XYZ.T, strict=True):
        b.insert(key, col.copy())
        b.insert("v" + key, np.zeros(3))
    b.insert("tag", np.arange(1, 4, dtype=np.int32))
    if numbers is not None:
        b.insert("atomic_number", np.array(numbers, dtype=np.uint64))
    b.insert("mass", np.array([55.845, 51.996, 55.845]))
    b.insert("type_id", np.array([1, 0, 1], dtype=np.uint64))
    f["atoms"] = b
    return f


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@needs_neighbor
def test_run_concentration_dimer(md):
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
    f = _frame([26, 24, 26])
    if md:
        driver.run(f, 0)
    else:
        driver.run(f)
    # Same cell as EAM.LaunchConcentrationDimerAcrossBoxForIndependentRequests.
    for key in ("energy", "energy_pair"):
        assert f.meta[key] == pytest.approx(0.05736140724089467, abs=0, rel=1e-8)
    assert np.shape(f.meta["stress"]) == (6,)
    for key in ("fx", "fy", "fz"):
        assert np.shape(f["atoms"][key]) == (3,)


@pytest.mark.parametrize("trailer", ["", "-1 1", "1 2", "2 0 nan 1", "0 1 extra", "1.5 1 2", "0 1 2"])
def test_constructor_rejects_invalid_polynomial(trailer):
    with pytest.raises(ValueError, match=r"degree|polynomial"):
        atv.potentials.EAM(TEXT.rsplit("\n", 2)[0] + "\n" + trailer, MAPPING, "cdeam")


@pytest.mark.parametrize("mapping", [{26: "Fe"}, {24: "Cr"}, {26: "Fe", 24: "Fe"}])
def test_constructor_requires_both_distinct_labels(mapping):
    with pytest.raises(ValueError, match="labels"):
        atv.potentials.EAM(TEXT, mapping, "cdeam")


@needs_neighbor
@pytest.mark.parametrize("numbers", [None, [26, 24, 14]])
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
        driver.run(_frame([26, 24, 26]))


@needs_neighbor
def test_evaluate_requires_metal():
    f = _frame([26, 24, 26])
    f.meta["units_style"] = "real"
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5.5, 0.3))
    driver.set_evaluator(atv.potentials.EAM(TEXT, MAPPING, "cdeam"))
    with pytest.raises(ValueError, match="metal"):
        driver.run(f)
