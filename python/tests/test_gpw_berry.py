"""Spin-resolved GPW polarization on explicit strings."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")

BOHR = 1 / 1.8897261245650618
WATER = ([8, 1, 1], [[5, 5, 5], [6.7, 5, 5.6], [4.2, 6.5, 5.6]])
H2 = ([1, 1], [[3, 3, 3], [3, 3, 4.4]])


def cell(system, shift=0.0):
    numbers, coords = system
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.meta["energy"] = 42.0
    frame.box = molpy.Box.cube(8 * BOHR)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    xyz = np.array(coords, dtype=float)
    xyz[:, 2] += shift
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values * BOHR)
    frame["atoms"] = atoms
    return frame


def calculation(system, spin=None):
    valence = {1: 1, 8: 6}
    basis = {1: "DZV-GTH-PADE", 8: "SZV-GTH-PADE"}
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
    # With six alpha and two beta electrons in water, the highest
    # occupied alpha state lies above the first empty beta state.
    frame = cell(WATER)
    method = calculation(WATER, (6, 2))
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
    assert a.scf_converged and b.scf_converged
    assert method.k_points.points == method.last_result.k_frac == berry.string_kpoints(2)
    assert method.last_result.energy_ha == b.energy_ha
    # The H2 inversion centre pinned by BerryDirectionMatchesPeriodicMomentsAndSpinPhases.
    assert a.phase_alpha[2] == pytest.approx(-2 * np.pi * 3.7 / 8, abs=1e-5)
    assert a.phase_alpha == a.phase_beta == a.phase_el
    assert a.dipole_e_ang[2] == pytest.approx(a.p_frac[2] * 8 * BOHR)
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
