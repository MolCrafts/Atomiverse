"""Molecular VV10 settings and result lifetime."""

import molpy
import numpy as np
import pytest

from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(
    not extension_available() or not hasattr(_cpp, "RKS"), reason="requires HF"
)


@pytest.fixture
def helium():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    block = molpy.Block()
    for axis in "xyz":
        block.insert(axis, np.zeros(1))
    block.insert("atomic_number", np.array([2], dtype=np.uint32))
    frame["atoms"] = block
    frame.box = molpy.Box.cube(30.0)
    return frame


@pytest.mark.parametrize("restricted", [True, False])
def test_nonlocal_energy_lifetime(helium, restricted):
    from atomiverse.scf import RKS, UKS

    mf = RKS("STO-3G", "WB97M") if restricted else UKS("STO-3G", 1, 1, xc="WB97M")
    assert not mf.vv10
    with pytest.raises(RuntimeError, match="converged"):
        mf.nonlocal_energy()
    mf.vv10 = True
    mf.run(helium)
    assert mf.nonlocal_energy() > 0
    enabled = mf.energy() - mf.nonlocal_energy()
    mf.vv10 = False
    mf.run(helium)
    assert mf.nonlocal_energy() == 0
    assert mf.energy() == pytest.approx(enabled, rel=0, abs=1e-11)
    mf.vv10 = True
    with pytest.raises(ValueError, match="VV10"):
        mf.forces(helium)
    with pytest.raises(RuntimeError, match="converged"):
        mf.nonlocal_energy()


def test_vv10_rejects_other_parent(helium):
    from atomiverse.scf import RKS

    mf = RKS("STO-3G", "PBE")
    mf.vv10 = True
    with pytest.raises(ValueError, match="WB97M"):
        mf.run(helium)
