"""Fixed-orbital CI root energies and spin multiplicities."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")

# PySCF 2.15.1, Cartesian STO-3G, neutral RHF, symmetry off, coordinates in Å.
# direct_spin1.kernel and CASCI.kernel total energies [Ha], spin_square multiplicities.
# Three roots, equal spin populations, fixed orbitals (canonicalization and natorb
# off), energy/residual thresholds 1e-12/1e-10 for both SCF and CI.
_H6 = [(0, 0, 0), (0, 0, 0.74), (0.30, 0.10, 2.00), (0.40, 0.20, 2.81), (0.12, 0.34, 4.21), (0.24, 0.30, 4.98)]
_LIH = [(0, 0, 0), (0, 0, 1.60)]


@pytest.mark.parametrize(
    "numbers,xyz,space,energies,spins",
    [
        ([1] * 6, _H6, (), [-3.3722034848713385, -2.91606478754815, -2.820994192280467], [1, 3, 3]),
        ([1] * 6, _H6, (6, 6), [-3.3722034848713385, -2.916064787548155, -2.820994192280475], [1, 3, 3]),
        ([3, 1], _LIH, (5, 2), [-7.882096599919185, -7.766004908444938, -7.748714845319906], [1, 3, 1]),
        ([3, 1], _LIH, (), [-7.8823243788834985, -7.766669009571788, -7.749414693730041], [1, 3, 1]),
    ],
)
@pytest.mark.parametrize("configured", [False, True])
def test_calc_energy_resolves_fixed_orbital_roots(numbers, xyz, space, energies, spins, configured):
    frame = _make_frame(numbers, [1.008 if z == 1 else 6.94 for z in numbers], xyz)
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    method = atv.scf.CASCI(rhf) if space else atv.scf.FCI(rhf)
    if configured:
        method.set_n_states(3)
        result = method.calc_energy(frame, *space)
    else:
        result = method.calc_energy(frame, *space, n_states=3)
    np.testing.assert_allclose(result.root_energies, energies, rtol=0, atol=1e-8)
    assert result.multiplicities == spins
    assert result.root_energies == sorted(result.root_energies)
    assert result.root_energies[0] == (result.e_casci if space else result.e_fci)
    assert result.e_corr == pytest.approx(result.root_energies[0] - rhf.energy(), abs=1e-12)
    assert frame.meta["energy"] == pytest.approx(rhf.energy() * 27.211386245988, abs=1e-8)
    if space == (5, 2):
        assert result.ncore == 1
        assert result.e_cas == pytest.approx(-1.0780843016748296, abs=1e-8)
    for name in ("root_energies", "multiplicities"):
        with pytest.raises(AttributeError):
            setattr(result, name, [])


@pytest.mark.parametrize("space", [(), (4, 4)])
@pytest.mark.parametrize("count", [6, 7, 8])
def test_calc_energy_resolves_close_singlet_and_quintet(space, count):
    # PySCF 2.15.1 direct_spin1.kernel, nroots=8, (2, 2), RHF/STO-3G
    # with the thresholds above. Roots 6 and 8 have the same exchange parity.
    xyz = [(0, 0, 0), (0, 0, 0.74), (0.3, 0.1, 7.0), (0.4, 0.2, 7.0 + 0.81)]
    frame = _make_frame([1] * 4, [1.008] * 4, xyz)
    rhf = atv.scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    method = atv.scf.CASCI(rhf) if space else atv.scf.FCI(rhf)
    method.set_n_states(count)
    result = method.calc_energy(frame, *space)
    energies = [
        -2.269150490700474,
        -1.7559505194470688,
        -1.6626435730710738,
        -1.3841215860633853,
        -1.3002075743829717,
        -1.1494327807974116,
        -1.149432780670376,
        -1.1494327804163214,
    ]
    np.testing.assert_allclose(result.root_energies, energies[:count], rtol=0, atol=1e-8)
    np.testing.assert_allclose(np.diff(result.root_energies[5:]), np.diff(energies[5:count]), rtol=0, atol=1e-12)
    assert result.multiplicities == [1, 3, 3, 1, 1, 1, 3, 5][:count]


@pytest.mark.parametrize("space", [(), (2, 2)])
def test_calc_energy_default_and_invalid_count(space):
    frame = _make_frame([1, 1], [1.008, 1.008], _H6[:2])
    frame.meta["units_style"] = "real"
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    method = atv.scf.CASCI(rhf) if space else atv.scf.FCI(rhf)
    result = method.calc_energy(frame, *space)
    assert result.root_energies == [result.e_casci if space else result.e_fci]
    assert result.multiplicities == [1]
    assert len(method.calc_energy(frame, *space, n_states=4).root_energies) == 4
    frame.meta["energy"] = -314.15
    for count in (-1, 0, 5):
        with pytest.raises(ValueError, match="n_states"):
            method.calc_energy(frame, *space, n_states=count)
        assert frame.meta["energy"] == -314.15


@pytest.mark.parametrize("space", [(), (2, 2)])
def test_set_n_states_persists_across_overrides_and_rejections(space):
    frame = _make_frame([1, 1], [1.008, 1.008], _H6[:2])
    rhf = atv.scf.RHF("STO-3G", tol=1e-12)
    method = atv.scf.CASCI(rhf) if space else atv.scf.FCI(rhf)
    assert method.n_states == 1
    method.set_n_states(3)
    with pytest.raises(AttributeError):
        method.n_states = 2
    for count in (-1, 0, 2001):
        with pytest.raises(ValueError, match="n_states"):
            method.set_n_states(count)
    assert method.calc_energy(frame, *space, n_states=1).multiplicities == [1]
    assert method.n_states == 3
    assert method.calc_energy(frame, *space).multiplicities == [1, 3, 1]
    method.set_n_states(5)
    with pytest.raises(ValueError, match="n_states"):
        method.calc_energy(frame, *space)
