"""Single-root analytic CASSCF force contract."""

import numpy as np
import pytest

from test_hf_bindings import h2_frame, scf, water_frame


@pytest.mark.parametrize(
    "style, factor", [("electronic", 1.0), ("real", 23.060547830619)]
)
def test_forces_full_active_space_and_frame_units(style, factor):
    frame = h2_frame()
    frame.meta["units_style"] = style
    method = scf.CASSCF(scf.RHF("STO-3G", tol=1e-12), 2, 2)
    forces = method.forces(frame)
    # PySCF 2.15.1, regressions/scf/multireference/casscf-gradient.jsonl
    gradient = np.zeros((2, 3))
    gradient[:, 2] = [-0.004554286543358543, 0.004554286543358543]
    np.testing.assert_allclose(
        -forces * (0.529177210903 / 27.211386245988), gradient, atol=1e-6, rtol=0
    )
    columns = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(columns, factor * forces, rtol=0, atol=1e-8)
    assert frame.meta["energy"] == pytest.approx(
        -1.1372838344885021 * 27.211386245988 * factor, abs=1e-8
    )


def test_forces_reject_unstationary_orbitals_before_publication():
    frame = water_frame()
    frame.meta["energy"] = 123.0
    method = scf.CASSCF(scf.RHF("STO-3G", tol=1e-12), 2, 2, 1.0, 1)
    with pytest.raises(ValueError, match="stationarity"):
        method.forces(frame)
    assert frame.meta["energy"] == 123.0


def test_forces_reject_state_average():
    method = scf.CASSCF(scf.RHF("STO-3G"), 2, 2)
    with pytest.raises(TypeError):
        method.forces(h2_frame(), weights=[0.5, 0.5])
    weighted = scf.CASSCF(scf.RHF("STO-3G"), 2, 2, weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="single unweighted root"):
        weighted.forces(h2_frame())
