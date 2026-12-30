"""Scalar PAW data admission and restricted ground-state energy."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

pytestmark = pytest.mark.skipif(not has_domain("pw"), reason="requires PW")
DATA = Path(__file__).resolve().parents[2] / "tests/data/pw/He.paw.UPF"


def helium():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix((np.eye(3) * (4.5 / 1.8897261245650618)).tolist()))
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.zeros(1))
    atoms.insert("atomic_number", np.array([2], dtype=np.uint32))
    frame["atoms"] = atoms
    return frame


def test_calc_energy_paw():
    # QE 7.6, He.paw.UPF (embedded ld1.x input), one He at the origin,
    # cubic 4.5 Bohr, Gamma, PBE, fixed occupation, one band, 64/600 Ry,
    # 40³ dense and smooth grids, conv_thr=1d-14 Ry, nosym, noinv.
    # Signed PAW Hartree/xc AE/PS, one-center and ! total energy in Ry / 2.
    provider = atv.pw.PawPseudopotential(str(DATA))
    pw = atv.pw.PW(potentials=[provider], ecut_ry=64, ecutrho_ry=600, rounded_pw92=True)
    assert pw.potentials[0].atomic_number == provider.valence == 2
    pw.set_mixing(0.25, 8)
    pw.set_grid([40] * 3)
    pw.set_convergence(1e-8)
    pw.set_max_iter(250)
    frame = helium()
    result = pw.calc_energy(frame)
    assert result.converged
    assert result.paw_residual < 1e-8
    expected = [1.370816935, -1.367917965, -0.856100835, 0.85294224]
    np.testing.assert_allclose(result.paw_terms_ha, expected, atol=1e-5, rtol=0)
    assert result.paw_energy_ha == pytest.approx(-0.000259620, abs=1e-5)
    assert result.energy_ha == pytest.approx(-2.993331460, abs=1e-5)
    assert frame.meta["energy"] == pytest.approx(result.energy_ha * 27.211386245988)
    # prefix.save/paw.txt, row-packed and doubled off the diagonal.
    np.testing.assert_allclose(result.paw_density, [[1.77809905781, 0.07107712858, 0.00071030326]], atol=1e-5, rtol=0)


def test_calc_energy_displaced_silicon():
    # QE 7.6, Si.paw.UPF, displaced primitive cell (angstrom), Gamma, PBE,
    # four fixed bands, 20/180 Ry, 32³ dense and smooth grids, nosym, noinv,
    # conv_thr=1d-12 Ry. Total and signed PAW energies in Ry / 2, then the
    # first two s-s and three s-p entries of the first atom in si.save/paw.txt.
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    cell = (np.ones((3, 3)) - np.eye(3)) * (5.43 / 2)
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    atoms = molpy.Block()
    for axis, first, second in zip("xyz", (0.04, 0.02, 0.01), (-0.03, 0.01, -0.02), strict=True):
        atoms.insert(axis, np.array([first, 5.43 / 4 + second]))
    atoms.insert("atomic_number", np.array([14, 14], dtype=np.uint32))
    frame["atoms"] = atoms
    provider = atv.pw.PawPseudopotential(str(DATA.with_name("Si.paw.UPF")))
    pw = atv.pw.PW(potentials=[provider], ecut_ry=20, ecutrho_ry=180, rounded_pw92=True)
    pw.set_grid([32] * 3)
    pw.set_mixing(0.25, 8)
    pw.set_convergence(1e-7)
    pw.set_max_iter(250)
    result = pw.calc_energy(frame)
    assert result.converged
    assert result.paw_residual < 1e-11
    assert result.energy_ha == pytest.approx(-46.05658217, abs=1e-5)
    terms = [4.531433375, -4.520851425, -41.302345715, 3.912710895]
    np.testing.assert_allclose(result.paw_terms_ha, terms, atol=1e-5, rtol=0)
    packed = [1.56250358712, -1.11784343602, -0.06179604856, 0.13689673188, 0.03027106913]
    np.testing.assert_allclose(result.paw_density[0][:5], packed, atol=1e-5, rtol=0)


@pytest.mark.parametrize("name", ["calc_forces", "calc_stress"])
def test_paw_rejects_derivatives_before_publication(name):
    frame = helium()
    frame.meta["energy"] = 7.0
    pw = atv.pw.PW(potentials=[atv.pw.PawPseudopotential(str(DATA))], ecut_ry=50)
    with pytest.raises(ValueError, match="PAW"):
        getattr(pw, name)(frame)
    assert frame.meta["energy"] == 7.0
    assert pw.last_result.iterations == 0


def test_md_rejects_paw_as_sole_force_source():
    from atomiverse.md import MD
    from atomiverse.md.integrator import VelocityVerlet

    frame = helium()
    frame["atoms"].insert("mass", np.array([4.002602]))
    sim = MD(units="real")
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(atv.pw.PW(potentials=[atv.pw.PawPseudopotential(str(DATA))], ecut_ry=64, ecutrho_ry=600))
    with pytest.raises(RuntimeError, match="missing required force source"):
        sim.run(frame, 0)


def test_paw_rejects_mixed_providers():
    paw = atv.pw.PawPseudopotential(str(DATA))
    with pytest.raises(TypeError):
        atv.pw.PW(potentials=[paw, atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=50)
    with pytest.raises(ValueError, match="PAW"):
        atv.pw.PW(potentials=[paw], ecut_ry=50, xc="LSDA")


def test_paw_set_spin_preserves_restricted_state():
    method = atv.pw.PW(potentials=[atv.pw.PawPseudopotential(str(DATA))], ecut_ry=50)
    method.set_spin(False, multiplicity=1)
    with pytest.raises(ValueError, match="PAW"):
        method.set_spin(True, multiplicity=3)
    assert not method.spin_polarized
    assert method.multiplicity == 1


@pytest.mark.parametrize("kind", ["gaussian", "methfessel_paxton"])
def test_paw_set_smearing_preserves_occupations(kind):
    method = atv.pw.PW(potentials=[atv.pw.PawPseudopotential(str(DATA))], ecut_ry=50)
    method.set_smearing("fermi_dirac", width_ry=0.03)
    with pytest.raises(ValueError, match="PAW"):
        method.set_smearing(kind, width_ry=0.05, order=2)
    assert (method.smearing, method.degauss, method.mp_order) == ("fermi_dirac", 0.03, 1)


def test_paw_density_grid_nyquist_bound():
    method = atv.pw.PW(potentials=[atv.pw.PawPseudopotential(str(DATA))], ecut_ry=64, ecutrho_ry=600)
    # floor(4.5 * sqrt(600) / (2 pi)) = 17, strictly below half the extent.
    method.set_grid([36, 34, 36])
    with pytest.raises(ValueError, match="PAW fft_grid"):
        method.calc_energy(helium())
    method.set_grid([36] * 3)
    method.set_max_iter(1)
    assert method.calc_energy(helium()).iterations == 1


@pytest.mark.parametrize(
    "old, new",
    [
        ('q_with_l="true"', 'q_with_l="false"'),
        ('has_so="false"', 'has_so="true"'),
        ('second_index="2"', 'second_index="1"'),
        ('mesh_size="985"', 'mesh_size="984"'),
    ],
)
def test_invalid_paw(tmp_path, old, new):
    bad = tmp_path / "bad.upf"
    bad.write_text(DATA.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match="UPF"):
        atv.pw.PawPseudopotential(str(bad))
