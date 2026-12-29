"""Full restricted singlet response of neutral 3ob molecules."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs
from atomiverse import units

pytestmark = needs("ATV_BUILD_SEMIEMPIRICAL")

# DFTB+ 26.1 nompi 101, 3ob-3-1 H(s), C/O(sp), Å, isolated, 0 K,
# atom SCC 1e-12 e (energy change from 1e-11 e below 1e-11 Ha).
# ThirdOrderFull, U' H/C/O = -0.1857/-0.1492/-0.1575 Ha, damping as below.
# Native linear response excludes third order. Use results.tag and eigenvec.bin
# for D and X = sqrt(D) Q (Niehaus et al., Phys Rev B 63, 085108).
# For B with rows e_j-e_last, frozen WriteHS shifts H_ss/S_ss at gross
# charges g-hB_j and g+hB_j give F B^T by central difference (h=0.05 e,
# repeated at 0.1 e). Since Q1=0 use X without its last column with B F B^T.
# Ascending sqrt(eig(D² + 4 X B F B^T X^T)) times 27.211386245988 eV/Ha.
# Zero-derivative rows use a separate undamped second-order SCC calculation.
_XYZ = {
    "OHH": [[0.0, 0, 0], [0.98, 0.02, -0.03], [-0.26, 0.96, 0.12]],
    "COHH": [[0.0, 0, 0], [1.21, 0, 0], [-0.58, 0.94, 0], [-0.61, -0.92, 0.04]],
}
_SPECTRA = [
    (
        "OHH",
        4.0,
        False,
        [
            16.7656172951,
            18.5057163540,
            20.5943972849,
            21.5362470071,
            23.0889263209,
            26.1351206837,
            33.4104870237,
            37.5098574882,
        ],
    ),
    (
        "OHH",
        None,
        False,
        [
            16.3921858670,
            18.2397239894,
            20.9036899094,
            21.0944736574,
            23.1219898777,
            26.0576369422,
            33.2505295381,
            37.6792125818,
        ],
    ),
    (
        "OHH",
        None,
        True,
        [
            16.1992657775,
            18.0531514746,
            20.8651952749,
            21.1301877916,
            23.5521728822,
            25.8392073653,
            32.9510225945,
            38.2146345077,
        ],
    ),
    (
        "COHH",
        4.0,
        False,
        [
            4.3249908951,
            8.1805051078,
            8.8264043363,
            9.3217568804,
            12.4055859947,
            17.6194220875,
            18.4212424761,
            20.3140580438,
            20.8934482820,
            21.2256272704,
            21.4632309119,
            22.4038910803,
            22.5666328039,
            22.7537771860,
            26.1395374414,
            27.2337578300,
            35.1330055462,
            35.7340017914,
            37.1447274227,
            40.4464238244,
            41.6461934387,
            42.2112494031,
            45.3897835271,
            58.3432643184,
        ],
    ),
    (
        "COHH",
        None,
        False,
        [
            4.3150769069,
            8.1772499584,
            8.8152696937,
            9.3391054352,
            12.3952126965,
            17.6515134143,
            18.4707442513,
            20.3398553631,
            20.9113401868,
            21.2847488168,
            21.4775784435,
            22.4055801018,
            22.7453083124,
            22.8374925149,
            26.9135189952,
            27.3144210257,
            35.1940230131,
            35.7554902033,
            37.1348470650,
            40.4475163931,
            41.6351192656,
            42.2036623557,
            45.3790225202,
            58.3266845513,
        ],
    ),
    (
        "COHH",
        None,
        True,
        [
            4.3130861866,
            8.1689256125,
            8.8339056444,
            9.4413208729,
            12.4162521424,
            17.5694480433,
            18.4897473285,
            20.2759946398,
            20.8596486214,
            21.2416310744,
            21.4337957911,
            22.3837903834,
            22.5916344645,
            22.7257018361,
            26.3274833000,
            27.1917788502,
            35.0943966941,
            35.6924124542,
            37.1337671153,
            40.4342703069,
            41.6546489796,
            42.3169661819,
            45.4166673359,
            58.7511323089,
        ],
    ),
]


def _frame(atoms):
    numbers = {"H": 1, "C": 6, "O": 8}
    xyz = np.asarray(_XYZ[atoms]).T
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([numbers[a] for a in atoms], dtype=np.uint32),
                "x": xyz[0].copy(),
                "y": xyz[1].copy(),
                "z": xyz[2].copy(),
            }
        }
    )
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "electronic"
    return frame


@pytest.fixture
def method():
    d = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    d.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    d.set_convergence(1e-12)
    d.set_max_iter(300)
    return d


@pytest.mark.parametrize("atoms,exponent,zero,expected", _SPECTRA)
def test_td_casida_projected_spectrum(method, atoms, exponent, zero, expected):
    frame = _frame(atoms)
    method.set_hydrogen_damping(exponent)
    if zero:
        method.set_hubbard_derivatives([0.0] * 96)
    result = method.td_casida(frame, len(expected))
    assert result.channel == atv.semiempirical.TdDftbChannel.singlet
    assert result.n_pair == len(expected)
    np.testing.assert_allclose(result.energy_ev, expected, atol=1e-4, rtol=0)
    charges = np.reshape(result.transition_charge, (result.n_pair, len(atoms)))
    np.testing.assert_allclose(charges.sum(axis=1), 0, atol=1e-12, rtol=0)
    omega = np.reshape(result.casida_ev2, (result.n_pair, result.n_pair))
    np.testing.assert_allclose(omega, omega.T, atol=1e-10, rtol=0)
    # Check the returned roots in energy units using normalized eigenvectors.
    _, vectors = np.linalg.eigh(omega)
    energies = np.asarray(result.energy_ev)
    residual = np.linalg.norm(omega @ vectors - vectors * energies**2, axis=0)
    assert np.max(residual / (2 * energies * 27.211386245988)) < 1e-9


def test_td_casida_preserves_frame_and_last_results(method):
    method.calc_energy(_frame("COHH"))
    previous = method.last_energy(), method.last_e2(), method.last_e3(), method.last_scc_iterations()
    charges = np.array(method.last_charges())
    frame = _frame("OHH")
    frame.meta["energy"] = 42.0
    before = {key: np.array(frame["atoms"][key]) for key in frame["atoms"]}
    result = method.td_casida(frame, 3)
    # With the same 26.1 orbitals, probes about g=0 omit the cubic curvature
    # and give 21.1180245756 eV for this coupled third root.
    assert result.energy_ev[2] == pytest.approx(20.5943972849, abs=1e-4, rel=0)
    assert previous == (method.last_energy(), method.last_e2(), method.last_e3(), method.last_scc_iterations())
    np.testing.assert_array_equal(method.last_charges(), charges)
    assert frame.meta["energy"] == 42.0
    assert set(frame["atoms"].keys()) == set(before)
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_td_casida_frontier_window_in_bohr(method):
    frame = _frame("OHH")
    bohr = units.convert(frame, "electron")
    result = method.td_casida(bohr, 2, n_occ_window=2, n_virt_window=1)
    assert result.pair_occ == [2, 3]
    assert result.pair_virt == [4, 4]
    reference = method.td_casida(frame, 2, n_occ_window=2, n_virt_window=1)
    np.testing.assert_allclose(result.energy_ev, reference.energy_ev, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.oscillator_strength, reference.oscillator_strength, atol=1e-10, rtol=0)
    assert max(result.oscillator_strength) > 0
    assert bohr.meta["units_style"] == "electron"


def test_td_casida_requires_complete_table(method):
    frame = _frame("OHH")
    unset = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    assert list(unset.hubbard_du_ha) == [0.0] * 96
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        unset.td_casida(frame, 1)
    partial = list(method.hubbard_du_ha)
    partial[8] = 0.0
    method.set_hubbard_derivatives(partial)
    with pytest.raises(ValueError, match="Z=8"):
        method.td_casida(frame, 1)
    method.set_hubbard_derivatives([0.0] * 96)
    method.calc_energy(frame)
    assert method.last_e3() == 0.0


@pytest.mark.parametrize("sk", ["mio", "threeob"])
def test_td_casida_rejects_lattice(sk):
    method = atv.semiempirical.DFTB3(getattr(atv.semiempirical.DftbSkSet, sk), atv.semiempirical.DftbBoundary.lattice)
    method.set_hubbard_derivatives([0.0] * 96)
    with pytest.raises(ValueError, match="ThreeOb cluster"):
        method.td_casida(_frame("OHH"), 1)
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        method.calc_energy(_frame("OHH"))


def test_td_casida_rejects_invalid_requests(method):
    frame = _frame("OHH")
    with pytest.raises(ValueError, match="n_states"):
        method.td_casida(frame, 0)
    with pytest.raises(ValueError, match="exceeds"):
        method.td_casida(frame, 2, n_occ_window=1, n_virt_window=1)
    with pytest.raises(ValueError, match="window"):
        method.td_casida(frame, 1, n_virt_window=-1)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        method.td_casida(frame, 1)
