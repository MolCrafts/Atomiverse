"""Fixed-geometry, neutral, closed-shell ALMO interaction energies."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "RHF"), reason="requires ATV_BUILD_HF")

_H2 = [(1, 0.0, 0.0, 0.0), (1, 0.74, 0.0, 0.0)]
_PARTNER = [(1, 0.25, 0.31, 2.11), (1, 0.25, 1.05, 2.11)]


def _frame(geometry, groups):
    z, x, y, zcoord = np.array(geometry).T
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    atoms.insert("atomic_number", z.astype(np.uint32))
    atoms.insert("mass", np.full(len(z), 1.008))
    for name, column in zip("xyz", (x, y, zcoord), strict=True):
        atoms.insert(name, column.copy())
    if groups is not None:
        atoms.insert("group_mask", np.array(groups, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_calc_energy():
    frame = _frame(_H2 + _PARTNER, [1, 1, 2, 2])
    frame.meta["energy"] = 42.0
    method = atv.scf.EDA("STO-3G", tol=5e-12, max_iter=80)
    assert (method.basis, method.tol, method.max_iter) == ("STO-3G", 5e-12, 80)
    r = method.calc_energy(frame)
    assert isinstance(r, atv.scf.EDAResult)
    assert frame.meta["energy"] == 42.0
    assert 0 < r.iterations <= method.max_iter
    assert r.residual < method.tol
    levels = (r.e0, r.e_product, r.e_frozen, r.e_block, r.e_relaxed)
    parts = (r.electrostatic, r.pauli, r.polarization, r.charge_transfer)
    assert all(isinstance(value, float) for value in (*levels, *parts, r.frozen_interaction))
    # H2 pair, Hartree, pinned by EDAResult in the C++ unit tests.
    assert abs(r.interaction - 0.006449821651775434) < 1e-8
    with pytest.raises(AttributeError):
        r.pauli = 0.0


@pytest.mark.parametrize("groups", [None, [1, 3], [1, 1]])
def test_invalid_partition(groups):
    with pytest.raises(ValueError, match="group_mask"):
        atv.scf.EDA("STO-3G").calc_energy(_frame(_H2, groups))


def test_odd_electron_fragments():
    with pytest.raises(ValueError, match="even"):
        atv.scf.EDA("STO-3G").calc_energy(_frame(_H2, [1, 2]))


def test_iteration_limit():
    with pytest.raises(RuntimeError, match="converge"):
        atv.scf.EDA("STO-3G", max_iter=1).calc_energy(_frame(_H2 + _PARTNER, [1, 1, 2, 2]))
