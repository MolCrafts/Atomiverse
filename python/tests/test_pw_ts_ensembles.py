"""Self-consistent TS in PW, compared with Quantum ESPRESSO 7.6 pw.x.

Si_nlcc.upf with the finite free-atom profile below, PBE, 12/48 Ry, both FFT grids 48³, nosym, noinv, Gamma
or automatic 2 1 1 0 0 0 (3 1 1 for k3, folded in the replay). Fixed nbnd=6 or nspin=2, tot_magnetization=2,
nbnd=7 (12 and 12 for the empty minority). FD nbnd=10, degauss=0.02 Ry, starting_magnetization(1)=1/6
for nspin=2. Davidson, startingwfc=atomic, conv_thr=1e-14 Ry, diago_thr_init=1e-12, mixing_beta=0.25.
Each geometry below ran with and without vdw_corr='TS', ts_vdw_econv_thr=1e-8.

Columns in the reference table are ! total energy, smearing contrib.,
Dispersion Correction (all Ha), VefftsvdW, VefftsvdW/vfree_pub by atom,
Forces acting on atoms (Ha/Bohr), total stress (xx yy zz xy xz yz in
eV/Å³), and total magnetization. Site data and unrounded EtsvdW were
read before forces(). Stock output supplies all energies and derivatives.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

pytestmark = pytest.mark.skipif(not has_domain("pw"), reason="requires PW")

DATA = Path(__file__).resolve().parents[2] / "tests/data"
CASES = ["rfd-g", "rfix-g-t", "rfix-k-t", "rfd-k", "ufix-g", "ufix-k", "ufd-k", "rfd-k-d", "rfd-k3", "ufix-g-e"]


def write_compact_si(target):
    """Match periodic images without changing the ionic operators or NLCC.

    QE 7.6 counts one image per atom at each grid point. Atomiverse keeps
    all images in reach. A smooth taper of PP_RHOATOM alone gives both
    codes the same Hirshfeld partition in this small skew cell.
    """
    source = DATA / "pw/Si_nlcc.upf"
    text = source.read_text()
    root = ET.fromstring(text)
    r = np.fromstring(root.find(".//PP_R").text, sep=" ")
    rho = root.find(".//PP_RHOATOM").text
    profile = np.fromstring(rho, sep=" ")
    x = np.clip((4.9 - r) / 0.9, 0, 1)
    profile *= x * x * (3 - 2 * x)
    target.write_text(text.replace(rho, "\n" + "\n".join(map(str, profile)) + "\n"))


@pytest.fixture(scope="module")
def silicon(tmp_path_factory):
    target = tmp_path_factory.mktemp("ts") / "Si.upf"
    write_compact_si(target)
    return atv.pw.UpfPseudopotential(str(target))


def _cell(case):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix([[5.7, 0.3, 0.2], [0, 5.5, 0.1], [0, 0, 5.3]]))
    xyz = np.array([[1.4, 1.25, 1.1], [3.2, 2.45, 2.1], [2.19, 3.93, 3.72]])
    if case.endswith("-t"):
        xyz[2] = [1.1, 3.38, 2.44]
    if "-d" in case:
        xyz[0, 0] += 0.03
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.full(3, 14, dtype=np.uint32))
    atoms.insert("mass", np.full(3, 28.0855))
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    return frame


def _method(silicon, case, enabled):
    pw = atv.pw.PW(
        potentials=[silicon],
        ecut_ry=12,
        xc="PBE",
        rounded_pw92=case.startswith("ufix"),
        dispersion=atv.pw.TS() if enabled else None,
    )
    pw.set_grid([48] * 3)
    if "-k" in case:
        pw.set_k_points(
            atv.pw.MonkhorstPack((3 if "k3" in case else 2, 1, 1), gamma_centered=True, time_reversal="k3" in case)
        )
    if case.startswith("u"):
        pw.set_spin(True, multiplicity=13 if "-e" in case else 3)
    if "fd" in case:
        pw.set_smearing("fermi_dirac", width_ry=0.02)
        pw.set_extra_bands(4)
    pw.set_mixing(0.25)
    pw.set_convergence(1e-10)
    pw.set_max_iter(250)
    return pw


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "off"])
def test_calc_energy_and_cached_derivatives(silicon, case, enabled):
    # The leading axes follow CASES and TS on/off, respectively.
    pin = np.load(DATA / "reference/pw_ts_ensembles.npy")[CASES.index(case), int(not enabled)]
    frame = _cell(case)
    pw = _method(silicon, case, enabled)
    result = pw.calc_energy(frame)
    assert result.converged
    assert result.n_kpts == (2 if "-k" in case else 1)
    assert result.energy_ha == pytest.approx(pin[0], abs=1e-5)
    assert result.e_entropy / 2 == pytest.approx(pin[1], abs=1e-5)
    assert result.magnetization == pytest.approx(pin[-1], abs=0.005 if "fd" in case else 1e-12)
    if enabled:
        assert result.ts_energy_ha < 0
        assert result.ts_energy_ha == pytest.approx(pin[2], abs=1e-7)
        np.testing.assert_allclose(result.ts_volumes, pin[3:6], rtol=1e-5, atol=0)
        np.testing.assert_allclose(result.ts_ratios, pin[6:9], rtol=1e-5, atol=0)
    else:
        assert result.ts_energy_ha == 0
        assert not result.ts_volumes and not result.ts_ratios
    forces = pw.calc_forces(frame)
    stress = pw.calc_stress(frame)
    np.testing.assert_allclose(forces.ravel() * (0.529177210903 / 27.211386245988), pin[9:18], atol=1e-4, rtol=0)
    np.testing.assert_allclose(stress, pin[18:24], atol=2e-3, rtol=0)
    np.testing.assert_array_equal(pw.calc_forces(frame), forces)
    np.testing.assert_array_equal(pw.calc_stress(frame), stress)
    assert pw.last_result.energy_ha == result.energy_ha


@pytest.mark.parametrize("smearing", ["gaussian", "methfessel_paxton"])
def test_set_smearing_preserves_ts_occupations_on_error(silicon, smearing):
    pw = _method(silicon, "rfd-g", True)
    with pytest.raises(ValueError, match="TS requires fixed or Fermi-Dirac"):
        pw.set_smearing(smearing, width_ry=0.03, order=2)
    assert (pw.smearing, pw.degauss, pw.mp_order) == ("fermi_dirac", 0.02, 1)
