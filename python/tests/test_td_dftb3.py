"""Restricted singlet and triplet response of neutral 3ob molecules."""

from pathlib import Path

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


@pytest.mark.parametrize("row,exponent", [(0, 4.0), (1, None), (2, None)])
def test_td_casida_projected_spectrum(method, row, exponent):
    # Columns 8 to 31 are all 24 formaldehyde roots.
    data = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/td_dftb3.npy")
    expected = data[row, 8:]
    frame = _frame("COHH")
    method.set_hydrogen_damping(exponent)
    if row == 2:
        method.set_hubbard_derivatives([0.0] * 96)
    result = method.td_casida(frame, len(expected))
    assert result.channel == atv.semiempirical.TdDftbChannel.singlet
    assert result.n_pair == len(expected)
    np.testing.assert_allclose(result.energy_ev, expected, atol=1e-4, rtol=0)
    charges = np.reshape(result.transition_charge, (result.n_pair, 4))
    np.testing.assert_allclose(charges.sum(axis=1), 0, atol=1e-12, rtol=0)
    omega = np.reshape(result.casida_ev2, (result.n_pair, result.n_pair))
    np.testing.assert_allclose(omega, omega.T, atol=1e-10, rtol=0)
    # Check the returned roots in energy units using normalized eigenvectors.
    _, vectors = np.linalg.eigh(omega)
    energies = np.asarray(result.energy_ev)
    residual = np.linalg.norm(omega @ vectors - vectors * energies**2, axis=0)
    assert np.max(residual / (2 * energies * 27.211386245988)) < 1e-9


def test_td_casida_triplet_needs_atomic_spin(method):
    se = atv.semiempirical
    frame = _frame("OHH")
    with pytest.raises(ValueError, match="set_spin"):
        method.td_casida(frame, 1, channel=se.TdDftbChannel.triplet)
    with pytest.raises(ValueError, match="atomic spin"):
        method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=True)
    method.set_spin([row for row in se.kDftbSpinConstantsPbeHa if row.z != 8])
    with pytest.raises(ValueError, match="Z=8"):
        method.td_casida(frame, 1, channel=se.TdDftbChannel.triplet)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"multiplicity": 3}, "closed shell"),
        ({"charge": 1}, "neutral"),
        ({"electronic_temperature": 300}, "zero electronic"),
    ],
)
def test_td_casida_triplet_rejects_incompatible_reference(kwargs, message):
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, **kwargs)
    with pytest.raises(ValueError, match=message):
        method.td_casida(_frame("OHH"), 1, channel=se.TdDftbChannel.triplet)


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
    se = atv.semiempirical
    method.set_spin(se.kDftbSpinConstantsPbeHa)
    triplet = method.td_casida(frame, 2, n_occ_window=2, n_virt_window=1, channel=se.TdDftbChannel.triplet)
    assert triplet.channel == se.TdDftbChannel.triplet
    assert len(triplet.energy_ev) == len(triplet.oscillator_strength) == triplet.n_pair == 2
    assert method.td_casida(frame, 3, channel=se.TdDftbChannel.singlet).energy_ev == result.energy_ev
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
    assert unset.hubbard_du_ha is None
    with pytest.raises(TypeError):
        method.set_hubbard_derivatives(unset.hubbard_du_ha)
    assert list(method.hubbard_du_ha) == list(atv.semiempirical.k3obHubbardDerivsHa)
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        unset.td_casida(frame, 1)
    partial = list(method.hubbard_du_ha)
    partial[8] = 0.0
    method.set_hubbard_derivatives(partial)
    with pytest.raises(ValueError, match="Z=8"):
        method.td_casida(frame, 1)
    method.set_hubbard_derivatives([0.0] * 96)
    assert list(method.hubbard_du_ha) == [0.0] * 96
    method.calc_energy(frame)
    assert method.last_e3() == 0.0
    frame["atoms"]["atomic_number"] = np.array([9, 1, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="unsupported element"):
        method.td_casida(frame, 1)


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


@pytest.mark.parametrize(
    "numbers,error,message",
    [
        ([1], ValueError, "even electron count"),
        ([6], RuntimeError, "non-positive orbital gap"),
        ([6] * 12, RuntimeError, "dense cap"),
    ],
)
def test_td_casida_rejects_invalid_pair_spaces(method, numbers, error, message):
    n = len(numbers)
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array(numbers, dtype=np.uint32),
                "x": np.arange(n, dtype=float),
                "y": np.zeros(n),
                "z": np.zeros(n),
            }
        }
    )
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    with pytest.raises(error, match=message):
        method.td_casida(frame, 1)
