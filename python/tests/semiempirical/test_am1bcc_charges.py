"""AM1-BCC and ABCG2 charges on acetate."""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _make_acetate_frame

# ── AM1-BCC / ABCG2 charges (the GAFF / GAFF2 charge model) ─────────

#: Acetate at a fixed geometry, and the charges of AmberTools 26.1
#: antechamber there. Tolerance 6e-4 e: sqm prints its AM1 charges
#: to 1e-3 and antechamber corrects that rounded table.
_ACETATE_BCC = [-0.204100, 0.899600, -0.861300, -0.861300, 0.009367, 0.009367, 0.009367]
_ACETATE_ABCG2 = [
    -0.204100,
    0.689000,
    -0.756000,
    -0.756000,
    0.009367,
    0.009367,
    0.009367,
]
_TOL_BCC = 6.0e-4  # [e]


class TestAM1BCCCharges:
    @pytest.mark.parametrize(
        "correction, expected",
        [("bcc", _ACETATE_BCC), ("abcg2", _ACETATE_ABCG2)],
    )
    def test_acetate_matches_antechamber(self, correction: str, expected: list[float]) -> None:
        """Equivalent atoms share one charge and the total is the net charge."""
        molecule = molpy.Atomistic.from_frame(_make_acetate_frame())
        method = atv.semiempirical.AM1(charge=-1, device="cpu")
        method.set_convergence(1e-10)
        model = atv.semiempirical.AM1BCCCharges(method=method, correction=correction)
        q = model.assign(molecule)
        raw = model.last_am1_result().mulliken_charges
        np.testing.assert_allclose(
            raw,
            [-0.272, 0.319, -0.596, -0.596, 0.048, 0.049, 0.049],
            atol=_TOL_BCC,
            rtol=0.0,
        )
        np.testing.assert_allclose(q, expected, atol=_TOL_BCC, rtol=0.0)
        assert q[2] == q[3] and q[4] == q[5] == q[6]
        assert q.sum() == pytest.approx(-1.0, abs=1e-6)

    def test_frame_without_bonds_raises(self) -> None:
        """BCC corrections are looked up per bond: a multi-atom frame with
        no bonds is refused before any SCF, never silently left as AM1."""
        molecule = molpy.Atomistic.from_frame(_make_acetate_frame(with_bonds=False))
        with pytest.raises(ValueError, match="no bonds"):
            atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=-1)).assign(molecule)
