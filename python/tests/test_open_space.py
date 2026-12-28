"""Methods for a molecule in open space keep it whole when a pair list wraps its atoms into the cell."""

import molpy
import numpy as np
import pytest

import atomiverse as av
from _domains import needs

BOX = 30.0
WATER = np.array([[0, 0, 0], [0.7572, 0.586, 0], [-0.7572, 0.586, 0]])


def _water(center):
    frame = molpy.Frame()
    atoms = molpy.Block()
    for column, k in zip((WATER + center).T, "xyz"):
        atoms.insert(k, column.copy())
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint64))
    atoms.insert("type_id", np.array([0, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    atoms.insert("charge", np.array([-0.8, 0.4, 0.4]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(BOX)
    frame.meta["units_style"] = "metal"
    return frame


_HF, _SQM = needs("ATV_BUILD_HF"), needs("ATV_BUILD_SEMIEMPIRICAL")
RADII, SCALES = [1.5, 1.2], [0.85, 0.85]


@pytest.mark.parametrize(
    "term",
    [
        pytest.param(lambda: av.GbObc1(RADII, SCALES), id="GbObc1"),
        pytest.param(lambda: av.GbObc2(RADII, SCALES), id="GbObc2"),
        pytest.param(lambda: av.D3Zero(), id="D3Zero", marks=_HF),
        pytest.param(lambda: av.RHF("STO-3G"), id="RHF", marks=_HF),
        pytest.param(lambda: av.RKS("STO-3G", "PBE"), id="RKS", marks=_HF),
        pytest.param(lambda: av.AM1(), id="AM1", marks=_SQM),
        pytest.param(lambda: av.GFN0(), id="GFN0", marks=_SQM),
        pytest.param(lambda: av.GFN1(), id="GFN1", marks=_SQM),
        pytest.param(lambda: av.GFN2(), id="GFN2", marks=_SQM),
        pytest.param(lambda: av.IPEA(), id="IPEA", marks=_SQM),
        pytest.param(lambda: av.DFTB0(), id="DFTB0", marks=_SQM),
        pytest.param(lambda: av.DFTB2(av.DftbSkSet.mio), id="DFTB2", marks=_SQM),
    ],
)
@needs("ATV_BUILD_POTENTIALS")
def test_molecule_across_the_cell_face(term):
    results = []
    for x in (BOX / 2, 0.1):  # the second one has an atom at x < 0
        frame = _water([x, BOX / 2, BOX / 2])
        driver = av.Evaluate(units="metal")
        driver.set_neighbor(av.NeighborList(6.0, 0.3))
        driver.set_evaluator(av.PairLJCut(1e-9, 1.0, 6.0))
        driver.set_evaluator(term())
        driver.run(frame)
        atoms = frame["atoms"]
        results.append((frame.meta["energy"], np.column_stack([atoms["f" + k] for k in "xyz"])))
    assert abs(results[0][0]) > 1e-6
    assert results[1][0] == pytest.approx(results[0][0], abs=1e-7)
    np.testing.assert_allclose(results[1][1], results[0][1], atol=1e-6)
