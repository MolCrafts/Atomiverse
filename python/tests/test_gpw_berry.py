"""Spin-resolved GPW polarization on explicit strings."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")

BOHR = 1 / 1.8897261245650618
WATER = ([8, 1, 1], [[5, 5, 5], [6.7, 5, 5.6], [4.2, 6.5, 5.6]])
H3 = ([1, 1, 1], [[3, 3, 3], [4.5, 3.3, 3.4], [3.6, 5.7, 4.8]])
SIO = ([14, 8], [[5, 5, 4], [5.6, 5.3, 6.8]])
H2 = ([1, 1], [[3, 3, 3], [3, 3, 4.4]])


def cell(system, dz=0.0, shift=0.0):
    numbers, coords = system
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.meta["energy"] = 42.0
    frame.box = molpy.Box.cube(8 * BOHR)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    xyz = np.array(coords, dtype=float)
    xyz[1, 2] += dz
    xyz[:, 2] += shift
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values * BOHR)
    frame["atoms"] = atoms
    return frame


def calculation(system, spin=None):
    valence = {1: 1, 8: 6, 14: 4}
    basis = {1: "DZV-GTH-PADE", 8: "SZV-GTH-PADE", 14: "DZVP-MOLOPT-GTH"}
    kinds = [atv.gpw.Kind(z, basis[z], f"GTH-PBE-q{valence[z]}") for z in sorted(set(system[0]))]
    method = atv.gpw.GpwDft(kinds, 240, "PBE")
    method.set_grid(1, 40)
    method.set_local_pp_on_grid(True)
    method.set_eps_default(1e-12)
    method.set_lindep_threshold(1e-8)
    method.set_convergence(1e-10, residual=1e-10)
    method.set_max_iter(200)
    if spin:
        method.set_spin(*spin)
    return method


def test_strings_and_mask():
    berry = atv.gpw.BerryPolarization()
    assert (berry.k_perp, berry.k_string) == (2, 4)
    with pytest.raises(ValueError, match="k_string"):
        berry.set_strings(1, 1)
    with pytest.raises(ValueError, match="direction"):
        berry.set_directions([False] * 3)
    with pytest.raises(AttributeError):
        berry.k_perp = 1
    berry.set_strings(1, 3)
    berry.set_directions([False, True, False])
    assert berry.directions == [False, True, False]
    assert berry.string_kpoints(1) == [[0, j / 3, 0] for j in range(3)]


def test_requires_built_neutral_periodic_insulator():
    frame = cell(H2)
    method = calculation(H2)
    berry = atv.gpw.BerryPolarization()
    berry.set_strings(1, 2)
    berry.set_directions([False, False, True])
    with pytest.raises(RuntimeError, match="build"):
        berry.compute(method, frame)
    method.build(frame)
    method.set_smearing("fermi_dirac")
    with pytest.raises(ValueError, match="smearing"):
        berry.compute(method, frame)
    method.set_smearing("none")
    method.set_nonperiodic(True)
    with pytest.raises(ValueError, match="periodic"):
        berry.compute(method, frame)
    method.set_nonperiodic(False)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="did not converge"):
        berry.compute(method, frame)
    method.set_spin(1, 0)
    with pytest.raises(ValueError, match="neutral"):
        berry.compute(method, frame)


def test_fixed_spin_occupations_with_overlapping_bands():
    # Two equivalent dimers. Occupying an antibonding alpha state while
    # leaving a bonding beta state empty gives a negative indirect gap.
    dimers = ([1] * 4, [[2, 2, 2], [2, 2, 3.4], [5, 5, 5], [5, 5, 6.4]])
    frame = cell(dimers)
    method = calculation(dimers, (3, 1))
    method.build(frame)
    berry = atv.gpw.BerryPolarization()
    berry.set_strings(1, 2)
    berry.set_directions([False, False, True])
    with pytest.raises(ValueError, match="band gap"):
        berry.compute(method, frame)


def test_cross_phase_cut_and_retain_result():
    # The inversion centre of H2 crosses L/2. The occupied phase changes
    # branch at pi while the neutral dipole stays zero modulo one electron.
    method = calculation(H2)
    frame = cell(H2)
    method.build(frame)
    berry = atv.gpw.BerryPolarization()
    berry.set_strings(1, 2)
    berry.set_directions([False, False, True])
    a = berry.compute(method, frame)
    b = berry.compute(method, cell(H2, shift=0.6))
    assert isinstance(a, atv.gpw.BerryPolarizationResult)
    assert a.computed == [False, False, True]
    assert a.phase_el[:2] == a.p_frac[:2] == a.dipole_e_ang[:2] == [0, 0]
    assert a.phase_alpha[2] < -2.8 and b.phase_alpha[2] > 2.8
    assert a.p_ion_frac == pytest.approx([0.75, 0.75, 7.4 / 8])
    assert a.quantum == b.quantum == 1
    assert abs(a.p_frac[2]) < 1e-5
    assert abs(b.p_frac[2]) < 1e-5
    assert frame.meta["energy"] == 42
    with pytest.raises(AttributeError):
        a.quantum = 2


@pytest.mark.parametrize("spin", [None, (1, 1)])
def test_all_axes_on_one_mesh(spin):
    frame = cell(H2)
    method = calculation(H2, spin)
    method.build(frame)
    berry = atv.gpw.BerryPolarization()
    berry.set_strings(2, 2)
    result = berry.compute(method, frame)
    assert result.scf_converged
    assert method.k_points.points == method.last_result.k_frac == berry.string_kpoints(2)
    assert method.last_result.energy_ha == result.energy_ha
    # The occupied bond centre is fixed by inversion, at (3, 3, 3.7) bohr.
    expected = -math.tau * np.array([3, 3, 3.7]) / 8
    for phase in (result.phase_alpha, result.phase_beta, result.phase_el):
        np.testing.assert_allclose(phase, expected, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.p_frac, 0, atol=1e-5, rtol=0)


# CP2K 2026.2 Quickstep GPW, PBE, the kinds and coordinates above in
# bohr, CORE_PPL GRID, NGRIDS 1, CUTOFF 240, REL_CUTOFF 40, EPS_DEFAULT
# 1e-12, EPS_EIGVAL 1e-8, EPS_SCF 1e-10. Gamma supercell 8 x 8 x (8 J)
# with J copies of the displaced primitive cell, MULTIPLICITY 1+J for H3.
# MOMENTS PERIODIC gives Z / [Z] in Debye. Spin phases are from occupied
# MO_CUBES STRIDE 1 (40 x 40 x 40J). Project exp(-2 pi i z / (8 J)) into
# each spin's orbitals and remove the (-1)^((J-1)*n_occ) sector permutation
# from its determinant. This distinguishes branches even at quantum two.
@pytest.mark.parametrize(
    "system,spin,j,dz,alpha,beta,dipole,period,quantum",
    [
        (H3, (2, 1), 2, 0, 0.000335275374, -2.598609328361, -0.5501611, 40.66793966, 1),
        (H3, (2, 1), 2, 0.04, -0.012405521163, -2.617062243138, -0.5487219, 40.66793966, 1),
        (H3, (2, 1), 3, 0, 0.000143918073, -2.600423556400, -0.8447166, 61.00190949, 1),
        (WATER, None, 2, 0, 2.897097348843, 2.897097348843, 2.935192, 40.66793966, 1),
        (WATER, None, 2, 0.04, 2.887105852694, 2.887105852694, 3.009200, 40.66793966, 1),
        (SIO, None, 2, 0, 1.921907132786, 1.921907132786, -11.72205, 40.66793966, 2),
        (SIO, None, 2, 0.04, 1.802922834747, 1.802922834747, -12.04226, 40.66793966, 2),
    ],
)
def test_periodic_moments(system, spin, j, dz, alpha, beta, dipole, period, quantum):
    frame = cell(system, dz=dz)
    method = calculation(system, spin)
    method.build(frame)
    berry = atv.gpw.BerryPolarization()
    berry.set_strings(1, j)
    berry.set_directions([False, False, True])
    result = berry.compute(method, frame)
    assert result.quantum == quantum
    assert -quantum / 2 < result.p_frac[2] <= quantum / 2
    assert abs(math.remainder(result.phase_alpha[2] - alpha, math.tau)) / math.tau <= 1e-5
    assert abs(math.remainder(result.phase_beta[2] - beta, math.tau)) / math.tau <= 1e-5
    assert result.phase_el[2] == pytest.approx((result.phase_alpha[2] + result.phase_beta[2]) / 2)
    assert abs(math.remainder(result.p_frac[2] - dipole / period, quantum)) / quantum <= 1e-5
    assert result.dipole_e_ang[2] == pytest.approx(result.p_frac[2] * 8 * BOHR)
    branch = (result.p_ion_frac[2] + result.p_el_frac[2] - result.p_frac[2]) / quantum
    assert branch == pytest.approx(round(branch), abs=1e-12)


def test_unequal_spin_on_four_transverse_strings():
    # CP2K 2026.2, H3 as above repeated 2x2x2, MULTIPLICITY 9.
    # In the 80^3 MO_CUBES use (1 ± T1)(1 ± T2)/4 for the four transverse
    # sectors (T translates by 8 bohr). Take the determinant phase in each
    # projected space as above, then average the four unwrapped angles.
    frame = cell(H3)
    method = calculation(H3, (2, 1))
    method.build(frame)
    berry = atv.gpw.BerryPolarization()
    berry.set_strings(2, 2)
    result = berry.compute(method, frame)
    alpha = [0.537920527132, -0.670017645366, 0.003945027932]
    beta = [-2.970016138630, -2.575894524970, -2.586290382485]
    for channel, reference in ((result.phase_alpha, alpha), (result.phase_beta, beta)):
        for actual, expected in zip(channel, reference, strict=True):
            assert abs(math.remainder(actual - expected, math.tau)) / math.tau <= 1e-5
