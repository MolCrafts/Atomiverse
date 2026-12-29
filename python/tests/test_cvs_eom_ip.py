"""Public contract of the restricted core-ionization method."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

import molpy
from atomiverse import scf
from atomiverse.scf import EOMIPCCSDResult


def test_cvs_eom_ip_ccsd():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, values in {
        "x": [0.0, 0.0],
        "y": [0.0, 0.0],
        "z": [0.0, 0.74],
        "mass": [1.0, 1.0],
    }.items():
        atoms.insert(key, np.array(values))
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    rhf = scf.RHF("STO-3G")
    method = scf.CCSD(rhf)
    for core, states in [(0, 1), (1, 0), (2, 1), (1, 3)]:
        with pytest.raises(ValueError, match=r"positive counts|core <= occupied|Too many"):
            method.cvs_eom_ip_ccsd(frame, core, states)
    rhf.set_density_fitting("JK")
    with pytest.raises(ValueError, match="exact integrals"):
        method.cvs_eom_ip_ccsd(frame, 1)
    rhf.set_density_fitting("none")
    result = method.cvs_eom_ip_ccsd(frame, n_core=1)
    assert isinstance(result, EOMIPCCSDResult)
    assert result.converged and result.ccsd_iterations > 0
    assert len(result.energy_ev) == len(result.residual_norm_ha) == 1
    assert result.residual_norm_ha[0] <= 1e-9
    assert result.e_ccsd_ha == pytest.approx(rhf.energy() + result.e_corr_ha)
    assert frame.meta["energy"] == pytest.approx(result.e_ccsd_ha * 27.211386245988)
    with pytest.raises(AttributeError):
        result.energy_ev = []
