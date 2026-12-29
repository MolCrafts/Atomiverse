"""Public vertical response of an insulating carbon chain."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_SEMIEMPIRICAL")

# DFTB+ 26.1 nompi 101, mio-1-1 s,p, neutral restricted 0 K, SCC and Ewald
# 1e-12, cells below in Å, full unshifted Monkhorst-Pack grids (N,1,1).
# The executable supplies the ground state only (results.tag, eigenvec.bin,
# WriteHS). Neutral ±0.1 e and ±0.05 e probes of H_ss/S_ss give periodic γ.
# Lowest eight sqrt(eig(D²+4X†GX)) in eV, X=sqrt(D/N)Q, G=γ or Wpp=-0.023 Ha
# (weighted Niehaus et al., PRB 63, 085108). 27.211386245988 eV/Ha.
_SPECTRA = [
    (
        2,
        1,
        [13.5791022794] * 2 + [13.7455604862] * 3 + [14.4673852871] + [15.1363101468] * 2,
        [11.8337338595] + [13.5791022794] * 2 + [13.7455604862] * 3 + [14.8918928384] + [15.1363101468],
    ),
    (2, 3, [7.3292507339] * 7 + [7.8222323362], [6.1131724394] + [7.3292507339] * 7),
    (2, 4, [6.1375944133] * 7 + [6.4948679702], [5.1879127034] + [6.1375944133] * 7),
    (
        4,
        1,
        [3.170825844] * 3 + [3.5211550022] + [6.5814843531] * 3 + [7.6276897609],
        [2.1980233013] + [3.170825844] * 3 + [5.6620584746] + [6.5814843531] * 3,
    ),
    (
        4,
        3,
        [3.1708381264] * 3 + [3.2813166687] + [6.5818456896] * 3 + [6.8628765071],
        [2.802898004] + [3.1708381264] * 3 + [6.1926091071] + [6.4239774449] + [6.5818456896] * 2,
    ),
    (4, 4, [3.9764075179] * 6 + [3.976409281] + [4.1454664332], [3.4468691504] + [3.9764068321] + [3.9764075179] * 6),
]


def _carbon(atoms, n, folded):
    x, length = ([0.0, 1.20], 2.70) if atoms == 2 else ([0.0, 1.20, 2.67, 3.91], 5.35)
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.full(atoms, 6, dtype=np.uint32),
                "x": np.array(x),
                "y": np.zeros(atoms),
                "z": np.zeros(atoms),
            }
        }
    )
    frame.box = molpy.Box.ortho([length, 18.0, 18.0])
    frame.meta["units_style"] = "electronic"
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    method.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
    method.set_convergence(1e-12)
    method.set_max_iter(300)
    method.set_ewald(10.0, 1e-12)
    method.set_k_points(atv.semiempirical.MonkhorstPack((n, 1, 1), time_reversal=folded))
    return method, frame


@pytest.mark.parametrize("atoms,n,singlet,triplet", _SPECTRA)
@pytest.mark.parametrize("folded", [True, False])
def test_carbon_roots(atoms, n, singlet, triplet, folded):
    method, frame = _carbon(atoms, n, folded)
    channels = atv.semiempirical.TdDftbChannel
    for channel, expected in [(channels.singlet, singlet), (channels.triplet, triplet)]:
        result = method.td_casida(frame, 8, channel)
        np.testing.assert_allclose(result.energy_ev, expected, atol=1e-4, rtol=0)
        assert result.n_pair == n * (2 * atoms) ** 2
        if n == 1:
            assert result.casida_ev2 and result.transition_charge
            assert not (
                result.bloch_casida_ev2 or result.bloch_transition_charge or result.pair_k_frac or result.pair_k_weight
            )


def test_folded_layout_and_frame():
    method, frame = _carbon(4, 3, True)
    before = {key: np.array(frame["atoms"][key]) for key in frame["atoms"]}
    frame.meta["energy"] = 42.0
    result = method.td_casida(frame, 1)
    assert result.transition_dipole == result.oscillator_strength == []
    assert result.transition_charge == result.casida_ev2 == []
    for key in ("pair_k_frac", "pair_k_weight", "bloch_transition_charge", "bloch_casida_ev2"):
        with pytest.raises(AttributeError):
            setattr(result, key, [])
    np.testing.assert_allclose(result.pair_k_weight, np.full(192, 1 / 3))
    points = np.array(result.pair_k_frac).reshape(3, 64, 3)
    np.testing.assert_allclose(points[:, :, 0], np.repeat([[-1 / 3], [1 / 3], [0]], 64, axis=1))
    np.testing.assert_array_equal(points[:, :, 1:], 0)
    q = np.array(result.bloch_transition_charge).reshape(3, 64, 4)
    np.testing.assert_allclose(q.sum(axis=2), 0, atol=1e-10)
    assert abs(q.imag).max() > 1e-3
    np.testing.assert_array_equal(q[1], q[0].conj())
    matrix = np.array(result.bloch_casida_ev2).reshape(192, 192)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-10, rtol=0)
    assert abs(matrix[:64, 128:]).max() > 1e-3
    assert frame.meta["energy"] == 42.0
    assert set(frame["atoms"].keys()) == set(before)
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_window_with_self_inverse_points():
    method, frame = _carbon(2, 4, True)
    method.set_k_points(atv.semiempirical.MonkhorstPack((4, 1, 1), gamma_centered=True))
    result = method.td_casida(frame, 8, n_occ_window=1, n_virt_window=2, coupling_scale=0)
    assert result.pair_occ == [3] * 8
    assert result.pair_virt == [4, 5] * 4
    assert sorted(result.pair_k_frac[::3]) == [-0.25, -0.25, 0, 0, 0.25, 0.25, 0.5, 0.5]
    np.testing.assert_allclose(result.energy_ev, result.ks_gap_ev, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="pairs"):
        method.td_casida(frame, 9, n_occ_window=1, n_virt_window=2)


def test_mesh_rejects_hubbard_correction():
    method, frame = _carbon(2, 3, True)
    u = [0.0] * 96
    u[6] = 1.0
    method.set_spin(u_eff=u)
    with pytest.raises(RuntimeError, match="u_eff"):
        method.td_casida(frame, 1)
