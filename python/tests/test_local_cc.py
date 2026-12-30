"""Fixed-domain spatial CCSD through the public energy evaluator."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")


def cluster(n):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([8, 1, 1], dtype=np.uint32), n))
    atoms.insert("mass", np.tile([15.999, 1.008, 1.008], n))
    k = np.repeat(np.arange(n), 3)
    atoms.insert("x", 3.12 * k + 0.037 * k * k)
    atoms.insert("y", np.tile([0.0, 0.7572, -0.7572], n) + 0.23 * k)
    atoms.insert("z", np.tile([0.1173, -0.4692, -0.4692], n) + 0.11 * k * k)
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    return frame


# PySCF 2.15.1, cluster(n) in Angstrom, Cartesian STO-3G, RHF settings below.
# rccsd.update_amps on P MP2 P, then DIIS(8) with increments P[(P R2 P)/D]P
# and full singles until both maxima and increments <= 1e-10. rccsd.energy,
# total energy and first residual maxima in Ha. Zero-cut energies independently
# checked with cc.CCSD.kernel at 1e-12. One rank digit per lower-triangle pair.
@pytest.mark.parametrize(
    "n,cutoff,ranks,first,ecorr,etot",
    [
        (
            2,
            0.00001,
            "0000040044004440044440033444003344440000000040000000044",
            [0.006078903242356644, 0.0207019081780199],
            -0.09895965911173771,
            -150.02258388129147,
        ),
        (2, 0, "4" * 55, [0.006099203964288055, 0.020695505000190427], -0.09921688158112718, -150.02284110376087),
        (
            3,
            0.00001,
            "000000000400056000554000466400046666000464665000332444200034366444000244664444000000000000400000000000054000000000000554",
            [0.005924060010139074, 0.01603230932330249],
            -0.1475940282946803,
            -225.0318462132869,
        ),
        (3, 0, "6" * 120, [0.005920058346619354, 0.0161193122535347], -0.14898663889087987, -225.0332388238831),
    ],
)
def test_projected_energy(n, cutoff, ranks, first, ecorr, etot):
    frame = cluster(n)
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_convergence(1e-12, 1e-10)
    rhf.set_init_guess("hcore")
    rhf.set_diis(8, 1)
    rhf.set_damping(0.0)
    method = atv.scf.CCSD(rhf)
    method.set_pno_threshold(cutoff)
    result = method.calc_energy(frame)
    assert method.pno_ranks == list(map(int, ranks))
    assert method.pno_first_residual == pytest.approx(first, abs=1e-8, rel=0)
    assert max(method.pno_residual) <= 1e-10
    assert result.e_corr == pytest.approx(ecorr, abs=1e-8, rel=0)
    assert result.e_tot == pytest.approx(etot, abs=1e-8, rel=0)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-8, rel=0)


@pytest.mark.parametrize("threshold", [-1.0, np.inf, np.nan])
def test_invalid_threshold(threshold):
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G"))
    with pytest.raises(ValueError, match="PNO"):
        method.set_pno_threshold(threshold)
    assert method.pno_threshold is None


def test_repeated_energy_and_controls():
    frame = cluster(2)
    rhf = atv.scf.RHF("STO-3G")
    rhf.set_convergence(1e-12, 1e-10)
    method = atv.scf.CCSD(rhf)
    method.set_pno_threshold(1e-5)
    method.set_diis(0)
    method.set_max_iter(200)
    for _ in range(2):
        result = method.calc_energy(frame)
        assert result.e_corr == pytest.approx(-0.09895965911173771, abs=1e-8, rel=0)
        assert max(method.pno_residual) <= 1e-10
    for name in ("pno_threshold", "pno_ranks", "pno_residual", "pno_first_residual"):
        with pytest.raises(AttributeError):
            setattr(method, name, None)
    method.set_frozen(2)
    assert not method.pno_ranks and method.pno_first_residual is None
    method.calc_energy(frame)
    assert len(method.pno_ranks) == 36
    method.set_pno_threshold(None)
    assert method.pno_threshold is None and method.pno_residual is None
    method.set_frozen(0)
    assert method.calc_energy(frame).e_corr == pytest.approx(-0.09921688158107093, abs=1e-8, rel=0)


@pytest.mark.parametrize("operation", ["calc_density", "ccsd_t", "eom_ip_ccsd", "eom_ea_ccsd"])
def test_unsupported_operations(operation):
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G"))
    method.set_pno_threshold(0.0)
    with pytest.raises(ValueError, match="PNO"):
        getattr(method, operation)(cluster(2))


def test_exact_reference_required():
    rhf = atv.scf.RHF("STO-3G")
    rhf.set_density_fitting("JK")
    method = atv.scf.CCSD(rhf)
    method.set_pno_threshold(1e-5)
    with pytest.raises(ValueError, match="exact"):
        method.calc_energy(cluster(2))


def test_no_virtuals():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([2], dtype=np.uint32))
    atoms.insert("mass", np.array([4.0026]))
    for axis in "xyz":
        atoms.insert(axis, np.zeros(1))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    method = atv.scf.CCSD(atv.scf.RHF("STO-3G"))
    method.set_pno_threshold(0.0)
    result = method.calc_energy(frame)
    assert result.iterations == 0
    assert result.e_corr == 0.0
    assert method.pno_ranks == [0]
    assert list(method.pno_residual) == [0.0, 0.0]
