"""Public ADP evaluation with an independently tabulated binary alloy."""

import gc
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
TEXT = (Path(__file__).resolve().parents[2] / "tests/data/synthetic.adp").read_text()
MAPPING = {13: "Al", 29: "Cu"}


def _frame(numbers=(13, 29, 29, 13, 29)):
    f = molpy.Frame()
    f.box = molpy.Box.cube(16)
    f.meta["units_style"] = "metal"
    b = molpy.Block()
    xyz = np.array([[1.1, 7.1, 8.2], [4.25, 7.84, 8.82], [14.64, 6.31, 8.58], [1.42, 9.42, 9.61], [1.92, 7.62, 5.68]])
    for key, col in zip("xyz", xyz.T, strict=True):
        b.insert(key, col.copy())
        b.insert("v" + key, np.zeros(5))
    b.insert("tag", np.arange(1, 6, dtype=np.int32))
    b.insert("mass", np.array([26.982, 63.546, 63.546, 26.982, 63.546]))
    b.insert("type_id", np.array([0, 1, 1, 0, 1], dtype=np.uint64))
    if numbers is not None:
        b.insert("atomic_number", np.array(numbers, dtype=np.uint64))
    f["atoms"] = b
    return f


def test_adp_properties():
    p = atv.potentials.ADP(TEXT, MAPPING)
    assert p.device == "cpu"
    assert p.neighbor_cutoff == 6.5


@needs_neighbor
def test_evaluate_repeats_mixed_periodic_site_gradients():
    # LAMMPS 22 Jul 2025 update 4, units metal, _frame(), pair_style adp,
    # pair_coeff * * synthetic.adp Al Cu, neighbor 0.3 bin, run 0.
    # pe, evdwl, gather_atoms('f') and pressure NULL pair * vol / 1.6021765e6.
    forces = [
        [0.2048190009928917, -0.5994168476543357, -0.5273112472280337],
        [-0.6141581349616794, -0.02640381728143154, 0.21161225180890628],
        [0.2609041956836077, 0.22080382318956632, 0.35776058887901624],
        [0.09665050344527452, 0.2303972822018937, 0.05570210634752129],
        [0.051784434839905524, 0.17461955954430725, -0.09776369980741023],
    ]
    virial = [
        -2.5030310488397536,
        0.4313500205634174,
        0.592053113360227,
        -0.4094342603519045,
        -0.2758540152551965,
        -0.04764603604943637,
    ]
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(6.5, 0.3))
    driver.set_evaluator(atv.potentials.ADP(TEXT, MAPPING))
    gc.collect()
    f = _frame()
    for _ in range(2):
        driver.run(f)
        for key in ("energy", "energy_pair"):
            assert f.meta[key] == pytest.approx(-1.6599266113633653, abs=0, rel=1e-8)
        atoms = f["atoms"]
        got = np.column_stack([atoms["f" + k] for k in "xyz"])
        np.testing.assert_allclose(got[np.argsort(atoms["tag"])], forces, rtol=1e-8, atol=0)
        np.testing.assert_allclose(f.meta["stress"], virial, rtol=1e-8, atol=0)


@needs("ATV_BUILD_MD")
def test_md_retains_adp():
    p = atv.potentials.ADP(TEXT, MAPPING)
    md = atv.md.MD(device="cpu", units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    md.set_neighbor(atv.neighbor.NeighborList(p.neighbor_cutoff, 0.3))
    md.set_evaluator(p)
    del p
    gc.collect()
    f = _frame()
    md.run(f, 0)
    # Same run 0 energy as the mixed cell above.
    assert f.meta["energy"] == pytest.approx(-1.6599266113633653, abs=0, rel=1e-8)


@needs_neighbor
@pytest.mark.parametrize("numbers", [None, (13, 29, 29, 13, 14)])
def test_evaluate_requires_mapped_atomic_numbers(numbers):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(6.5, 0.3))
    driver.set_evaluator(atv.potentials.ADP(TEXT, MAPPING))
    with pytest.raises((RuntimeError, ValueError, IndexError), match="atomic_number"):
        driver.run(_frame(numbers))


@needs_neighbor
def test_evaluate_requires_metal():
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6.5, 0.3))
    driver.set_evaluator(atv.potentials.ADP(TEXT, MAPPING))
    f = _frame()
    f.meta["units_style"] = "real"
    with pytest.raises(ValueError, match="metal"):
        driver.run(f)


@pytest.mark.parametrize("cutoff", [None, pytest.param(6.4, marks=needs_neighbor)])
def test_evaluate_requires_covering_list(cutoff):
    driver = atv.Evaluate(units="metal").set_evaluator(atv.potentials.ADP(TEXT, MAPPING))
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    with pytest.raises(RuntimeError, match=r"neighbor|Neighbor|cutoff"):
        driver.run(_frame())


@needs_neighbor
def test_evaluate_rejects_coincident_sites():
    f = _frame()
    for key in "xyz":
        f["atoms"].insert(key, np.full(5, 4.0))
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(6.5, 0.3))
    with pytest.raises(ValueError, match="positive"):
        driver.set_evaluator(atv.potentials.ADP(TEXT, MAPPING)).run(f)
