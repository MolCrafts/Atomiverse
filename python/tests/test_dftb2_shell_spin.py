"""Public molecular shell spin options."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as av


@pytest.mark.parametrize("entry", ["ss", "sp"])
def test_shell_spin_uses_non_pp_constants(entry):
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([7, 8], dtype=np.uint32),
                "x": np.array([0.0, 1.20]),
                "y": np.zeros(2),
                "z": np.zeros(2),
            }
        }
    )
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    d = av.DFTB2(av.DftbSkSet.mio, charge=0, multiplicity=2).predictor(1)
    d.boundary = av.DftbBoundary.cluster
    d.spin_w_ha = av.kDftbSpinConstantsPbeHa
    d.scc_tol = 1e-10
    d.forces(frame)
    collapsed = d.last_energy()
    d.shell_resolved_spin = True
    f = d.forces(frame).copy()
    energy = d.last_energy()
    assert abs(energy - collapsed) > 1e-7
    assert sum(d.last_mulliken_spin()) == pytest.approx(1, abs=1e-10)
    assert d.last_scc_residual() <= d.scc_tol
    table = d.spin_w_ha
    nitrogen = next(row for row in table if row.z == 7)
    (ss, sp), (_, pp) = nitrogen.w_ha
    if entry == "ss":
        ss += 0.01
    else:
        sp += 0.005
    nitrogen.w_ha = [[ss, sp], [sp, pp]]
    d.spin_w_ha = table
    assert np.max(abs(d.forces(frame) - f)) > 1e-9
    assert abs(d.last_energy() - energy) > 1e-9
    d.shell_resolved_spin = False
    d.forces(frame)
    assert d.last_energy() == pytest.approx(collapsed, abs=1e-10)
