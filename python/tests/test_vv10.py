"""VV10 nonlocal correlation of RKS and UKS: energies, settings and result lifetime."""

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "RKS"), reason="requires HF")


def _frame(numbers, positions):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    block = molpy.Block()
    for axis, column in zip("xyz", np.transpose(np.asarray(positions, dtype=float)), strict=True):
        block.insert(axis, column.copy())
    block.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame["atoms"] = block
    frame.box = molpy.Box.cube(40.0)
    return frame


@pytest.fixture
def helium():
    return _frame([2], [[0, 0, 0]])


def _method(restricted):
    from atomiverse.scf import RKS, UKS

    return RKS("STO-3G", "WB97M") if restricted else UKS("STO-3G", 1, 1, xc="WB97M")


# PySCF 2.15.1 with libxc 7.2.2, dft.RKS and dft.UKS: xc="wb97m-v", spherical def2-TZVPPD, O (0, 0, 0),
# H (1.41, 1.09, -0.22), H (-1.28, 1.13, 0.62) Bohr, grids.level=3, grids.alignment=1,
# grids.build(sort_grids=False), nlcgrids=grids, small_rho_cutoff=0, disp=None, conv_tol=1e-12,
# conv_tol_grad=1e-8. nlc=0 gives the first number, nlc="" the other two: kernel() and
# numint.nr_nlc_vxc on the converged total density.
@pytest.mark.parametrize(
    "charge,semilocal,total,nonlocal_part",
    [
        (0, -76.47872177441522, -76.4361502694984, 0.042570653798592574),
        (1, -76.00808455990831, -75.96895119081542, 0.03913293783645161),
    ],
)
def test_water_matches_the_reference_energies(charge, semilocal, total, nonlocal_part):
    from atomiverse.scf import RKS, UKS

    bohr = np.array([[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]])
    frame = _frame([8, 1, 1], bohr * 0.529177210903)
    for enabled, reference in ((False, semilocal), (True, total)):
        settings = {"xc": "WB97M", "charge": charge, "tol": 1e-12, "max_iter": 200}
        mf = UKS("def2-TZVPPD", 5, 4, **settings) if charge else RKS("def2-TZVPPD", **settings)
        mf.set_grid("Fine")
        mf.set_init_guess("minao")
        mf.set_convergence(1e-12, residual=1e-8)
        mf.set_vv10(enabled)
        mf.calc_energy(frame)
        assert mf.converged()
        assert mf.energy() == pytest.approx(reference, rel=0, abs=1e-9)
        assert mf.nonlocal_energy() == pytest.approx(nonlocal_part if enabled else 0, rel=0, abs=1e-9)


@pytest.mark.parametrize("restricted", [True, False])
def test_nonlocal_energy_belongs_to_the_last_converged_run(helium, restricted):
    mf = _method(restricted)
    assert not mf.vv10
    with pytest.raises(RuntimeError, match="converged"):
        mf.nonlocal_energy()
    mf.set_vv10(True)
    mf.calc_energy(helium)
    assert mf.nonlocal_energy() > 0
    # One function: the density, and with it the rest of the energy, cannot change.
    rest = mf.energy() - mf.nonlocal_energy()
    mf.set_vv10(False)
    mf.calc_energy(helium)
    assert mf.nonlocal_energy() == 0
    assert mf.energy() == pytest.approx(rest, rel=0, abs=1e-11)
    mf.set_vv10(enabled=True)
    with pytest.raises(ValueError, match="VV10"):
        mf.calc_forces(helium)
    with pytest.raises(RuntimeError, match="converged"):
        mf.nonlocal_energy()


@pytest.mark.parametrize("restricted", [True, False])
def test_a_driver_refuses_vv10(helium, restricted):
    import atomiverse as atv

    mf = _method(restricted)
    mf.set_vv10(True)
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(mf)
    with pytest.raises(ValueError, match="VV10"):
        driver.run(helium)


def test_set_vv10_requires_wb97m():
    from atomiverse.scf import RKS

    mf = RKS("STO-3G", "PBE")
    with pytest.raises(ValueError, match="WB97M"):
        mf.set_vv10(True)
    assert not mf.vv10
