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


@pytest.mark.parametrize("name", ["calc_forces", "calc_stress"])
def test_paw_rejects_derivatives_before_publication(name):
    frame = helium()
    frame.meta["energy"] = 7.0
    pw = atv.pw.PW(potentials=[atv.pw.PawPseudopotential(str(DATA))], ecut_ry=50)
    with pytest.raises(ValueError, match="PAW"):
        getattr(pw, name)(frame)
    assert frame.meta["energy"] == 7.0
    assert pw.last_result.iterations == 0


def test_paw_rejects_mixed_providers():
    paw = atv.pw.PawPseudopotential(str(DATA))
    with pytest.raises(TypeError):
        atv.pw.PW(potentials=[paw, atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=50)
    with pytest.raises(ValueError, match="PAW"):
        atv.pw.PW(potentials=[paw], ecut_ry=50, xc="LSDA")
    method = atv.pw.PW(potentials=[paw], ecut_ry=50)
    method.set_spin(True)
    with pytest.raises(ValueError, match="PAW"):
        method.calc_energy(helium())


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
