"""Frame selection and borrowed RHF state across counterpoise calls."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

_HAS_HF = extension_available() and hasattr(_cpp, "RHF")
pytestmark = pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")
if _HAS_HF:
    from atomiverse import scf


@pytest.fixture
def dimer():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([2, 2], dtype=np.uint32))
    atoms.insert("mass", np.full(2, 4.003))
    atoms.insert("x", np.array([0.0, 1.5]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    atoms.insert("group_mask", np.array([1, 2], dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_run_preserves_frame_and_restores_ghosts(dimer):
    assert atv.scf.Counterpoise is scf.Counterpoise
    method = scf.RHF("STO-3G")
    method.set_ghost_atoms([1])
    method.ghost_atoms.clear()
    assert method.ghost_atoms == [1]
    dimer.meta["energy"] = 42.0
    r = scf.Counterpoise().run(dimer, method)
    assert isinstance(r, atv.scf.CounterpoiseResult)
    assert method.ghost_atoms == [1]
    assert r.e_int_cp == pytest.approx(r.e_int_raw - r.bsse, abs=1e-12)
    assert method.iterations() == r.iterations[-1]
    assert dimer.meta["energy"] == 42.0
    np.testing.assert_array_equal(dimer["atoms"]["x"], [0, 1.5])
    np.testing.assert_array_equal(dimer["atoms"]["group_mask"], [1, 2])
    for name in (
        "e_dimer",
        "e_a",
        "e_b",
        "e_a_ghost",
        "e_b_ghost",
        "bsse",
        "e_int_cp",
        "e_int_raw",
    ):
        with pytest.raises(AttributeError):
            setattr(r, name, 0)


def test_ghost_charge_analyses(dimer):
    method = scf.RHF("STO-3G")
    method.set_ghost_atoms([1])
    method.calc_energy(dimer)
    assert sum(method.mulliken()[0]) == pytest.approx(0, abs=1e-12)
    np.testing.assert_array_equal(method.lowdin_spin(dimer), np.zeros(2))
    with pytest.raises(ValueError, match="ghost atoms"):
        method.lowdin_charge(dimer)
    for model in (scf.MKCharges(), scf.ChelpgCharges()):
        with pytest.raises(ValueError, match="ghost atoms"):
            model.fit(method, dimer)


def test_run_invalidates_population_cache(dimer):
    method = scf.RHF("STO-3G")
    method.calc_energy(dimer)
    method.mulliken()
    scf.Counterpoise().run(dimer, method)
    with pytest.raises(RuntimeError, match="converged solve"):
        method.mulliken()
    method.calc_energy(dimer)
    method.mulliken()


def test_run_rejects_overlap_and_charge(dimer):
    cp = scf.Counterpoise()
    with pytest.raises(ValueError, match="neutral"):
        cp.run(dimer, scf.RHF("STO-3G", charge=1))
    dimer["atoms"]["atomic_number"][0] = 1
    with pytest.raises(ValueError, match="even electron"):
        cp.run(dimer, scf.RHF("STO-3G"))
    dimer["atoms"]["atomic_number"][0] = 2
    dimer["atoms"]["group_mask"][0] = 3
    with pytest.raises(ValueError, match="group_mask"):
        cp.run(dimer, scf.RHF("STO-3G"))


def test_run_restores_after_ghost_nonconvergence(dimer):
    # Occupying all STO-3G orbitals makes AB, A and B stationary. The
    # ghost partner adds a virtual orbital, so two cycles no longer suffice.
    method = scf.RHF("STO-3G", tol=1e-12, max_iter=2)
    method.set_init_guess("hcore")
    method.set_ghost_atoms([0])
    with pytest.raises(RuntimeError, match="B ghost"):
        scf.Counterpoise().run(dimer, method)
    assert method.ghost_atoms == [0]
