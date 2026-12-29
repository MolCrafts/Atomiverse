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
    with pytest.raises(ValueError, match="sum to the RHF charge"):
        cp.run(dimer, scf.RHF("STO-3G", charge=1))
    dimer["atoms"]["atomic_number"][0] = 1
    with pytest.raises(ValueError, match="even electron"):
        cp.run(dimer, scf.RHF("STO-3G"))
    dimer["atoms"]["atomic_number"][0] = 2
    dimer["atoms"]["group_mask"][0] = 3
    with pytest.raises(ValueError, match="group_mask"):
        cp.run(dimer, scf.RHF("STO-3G"))


@pytest.mark.parametrize(
    "options, diagnostic",
    [
        ({"charges": (2, 0)}, "sum to the RHF charge"),
        ({"multiplicities": (3, 1)}, "singlet"),
        ({"charges": (1, -1)}, "positive even"),
        ({"charges": (2, -2)}, "positive even"),
        ({"charges": (-4, 4)}, "positive even"),
    ],
)
def test_run_rejects_invalid_fragment_state(dimer, options, diagnostic):
    method = atv.scf.RHF("STO-3G")
    method.set_ghost_atoms([1])
    with pytest.raises(ValueError, match=diagnostic):
        atv.scf.Counterpoise().run(dimer, method, **options)
    assert method.charge == 0
    assert method.ghost_atoms == [1]


def test_run_restores_after_ghost_nonconvergence(dimer):
    # Occupying all STO-3G orbitals makes AB, A and B stationary. The
    # ghost partner adds a virtual orbital, so two cycles no longer suffice.
    method = scf.RHF("STO-3G", tol=1e-12, max_iter=2)
    method.set_init_guess("hcore")
    method.set_ghost_atoms([0])
    with pytest.raises(RuntimeError, match="B ghost"):
        scf.Counterpoise().run(dimer, method)
    assert method.ghost_atoms == [0]


def test_run_restores_charged_dimer_after_neutral_fragment(dimer):
    # PySCF 2.15.1 Cartesian RHF/STO-3G kernel() totals in Eh, Li+ at the
    # origin and He at (1.5, 0, 0) Å. Singlets, MINAO, CDIIS(8, 1),
    # conv_tol=1e-11, conv_tol_grad=1e-8/sqrt(2), conv_check=False.
    dimer["atoms"]["atomic_number"][0] = 3
    dimer["atoms"]["mass"][0] = 6.94
    method = atv.scf.RHF("STO-3G", charge=1, tol=1e-11, max_iter=200)
    method.set_convergence(method.tol, residual=1e-8)
    r = atv.scf.Counterpoise().run(dimer, method, charges=(1, 0))
    assert method.charge == 1
    np.testing.assert_allclose(
        (r.e_dimer, r.e_a, r.e_b, r.e_a_ghost, r.e_b_ghost),
        (-9.941202258512304, -7.135447629014113, -2.807783957539974, -7.135447629593026, -2.812798352153293),
        atol=1e-8,
        rtol=0,
    )


@pytest.mark.parametrize(
    "ionic, expected",
    [
        (
            True,
            (
                -149.52232735697032,
                -75.31309661887404,
                -74.05512696667361,
                -75.31309809374142,
                -74.05552770672958,
                -0.00040221492334069353,
                -0.15410377142266896,
                -0.15370155649932826,
            ),
        ),
        (
            False,
            (
                -149.92487753901574,
                -74.96302313846292,
                -74.96302313846292,
                -74.96302467695097,
                -74.96302467695119,
                -3.076976327065495e-06,
                0.001168737910091977,
                0.0011718148864190425,
            ),
        ),
    ],
)
def test_run_fragment_energies(ionic, expected):
    # PySCF 2.15.1 RHF/STO-3G, Cartesian, spin=0, coordinates below in Å.
    # Five kernel() totals in Eh for AB, A, B, A+ghost-B, ghost-A+B, then
    # signed BSSE, raw and corrected differences. MINAO, CDIIS(8,1),
    # conv_tol=1e-11, conv_tol_grad=1e-8/sqrt(2), conv_check=False.
    xyz = np.array([[x, y, z] for x in (0.0, 4.0) for y, z in [(0.0, 0.1173), (0.7572, -0.4692), (-0.7572, -0.4692)]])
    groups = np.array([1, 1, 1, 2, 2, 2], dtype=np.uint64)
    if ionic:
        xyz[4] = [0.95, 0.0, 0.3673]
        groups[4] = 1
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1] * 2, dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008] * 2))
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("group_mask", groups.copy())
    frame["atoms"] = atoms
    method = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    method.set_init_guess("minao")
    method.set_convergence(1e-11, residual=1e-8)
    method.set_diis(8, 1)
    method.set_max_memory_mb(4000)
    method.set_ghost_atoms([1])
    cp = atv.scf.Counterpoise()
    r = cp.run(frame, method, charges=(1, -1), multiplicities=(1, 1)) if ionic else cp.run(frame, method)
    actual = (r.e_dimer, r.e_a, r.e_b, r.e_a_ghost, r.e_b_ghost, r.bsse, r.e_int_raw, r.e_int_cp)
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
    assert method.charge == 0
    assert method.ghost_atoms == [1]
    assert method.iterations() == r.iterations[-1]
    np.testing.assert_array_equal(frame["atoms"]["group_mask"], groups)
    for axis, column in zip("xyz", xyz.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][axis], column)
