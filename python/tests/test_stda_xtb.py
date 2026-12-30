"""Vertical singlet sticks from a fixed isolated sTDA-xTB reference."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_SEMIEMPIRICAL")


def _frame():
    xyz = np.array([[0, 0, 0], [0, 1.43, 1.11], [0, -1.43, 1.11]]) / 1.8897261245650618
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
                **{axis: xyz[:, d].copy() for d, axis in enumerate("xyz")},
            }
        }
    )
    frame.meta["units_style"] = "electronic"
    return frame


def test_solve_returns_selected_pairs_and_singlet():
    # Water at 12 eV from StdaXtb.SolveProjectedSinglets.
    method = atv.semiempirical.StdaXtb(_frame(), energy_cutoff_ev=12.0)
    sticks = method.solve(n_states=1)
    assert isinstance(sticks, atv.semiempirical.StdaXtbResult)
    assert sticks.n_primary == 5
    assert len(sticks.pair_occ) == len(sticks.pair_virt) == len(sticks.gap_ev) == 16
    assert (sticks.pair_occ[0], sticks.pair_virt[0]) == (3, 4)
    assert sticks.gap_ev[0] == pytest.approx(14.33731930923862, abs=1e-6)
    np.testing.assert_allclose(sticks.energy_ev, [7.512719426403197], atol=1e-6, rtol=0)
    np.testing.assert_allclose(sticks.oscillator_strength, [0.042027303284514476], atol=1e-6, rtol=0)
    assert len(sticks.residual_ha) == 1
    assert sticks.residual_ha[0] <= 1e-9
    with pytest.raises(ValueError, match="insufficient positive roots"):
        method.solve(6)


def test_selection_parameters_are_read_only():
    default = atv.semiempirical.StdaXtb(_frame(), energy_cutoff_ev=12.0)
    assert default.energy_cutoff_ev == pytest.approx(12.0, rel=1e-15)
    assert default.pt_threshold_ha == 1e-4
    custom = atv.semiempirical.StdaXtb(_frame(), energy_cutoff_ev=18.5, pt_threshold_ha=2.5e-5)
    assert custom.energy_cutoff_ev == pytest.approx(18.5, rel=1e-15)
    assert custom.pt_threshold_ha == 2.5e-5
    with pytest.raises(AttributeError):
        custom.energy_cutoff_ev = 12.0
    with pytest.raises(AttributeError):
        custom.pt_threshold_ha = 0.0


def test_reference_preserves_frame_and_owns_geometry():
    frame = _frame()
    frame.meta["energy"] = 43.0
    before = {k: np.array(frame["atoms"][k]) for k in ("x", "y", "z", "atomic_number")}
    method = atv.semiempirical.StdaXtb(frame, 18.0)
    sticks = method.solve(3)
    assert frame.meta["energy"] == 43.0
    for k, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][k], values)
    frame["atoms"]["y"] = np.zeros(3)
    np.testing.assert_allclose(method.solve(1).energy_ev, sticks.energy_ev[:1], atol=1e-10, rtol=0)
    with pytest.raises(AttributeError):
        sticks.energy_ev = []
    with pytest.raises(ValueError, match="invalid number of states"):
        method.solve(0)


@pytest.mark.parametrize("cut,pt", [(0.0, 1e-4), (np.nan, 0.0), (12.0, -1.0), (12.0, np.inf), (0.01, 0.0), (6.0, 1e-4)])
def test_constructor_rejects_invalid_windows(cut, pt):
    with pytest.raises(ValueError, match=r"cutoff|window|primary"):
        atv.semiempirical.StdaXtb(_frame(), cut, pt)


@pytest.mark.parametrize(
    "column,values",
    [("atomic_number", [9, 1, 1]), ("atomic_number", [7, 1, 1]), ("y", [0.0, 0.0, 0.0]), ("x", [np.inf, 0.0, 0.0])],
)
def test_constructor_rejects_invalid_molecules(column, values):
    frame = _frame()
    frame["atoms"][column] = np.array(values, dtype=np.uint32 if column == "atomic_number" else float)
    with pytest.raises(ValueError, match=r"atomic_number|even number|coincident|finite"):
        atv.semiempirical.StdaXtb(frame, 18.0)
