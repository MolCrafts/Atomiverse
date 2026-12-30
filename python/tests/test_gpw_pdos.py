"""Shell projections of the SCF orbitals returned by gpw.Dos.compute."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")


def _closure(result):
    raw = result.shell_weights
    curves = np.asarray(result.shell_dos)
    total = 0.0
    for s, spin in enumerate(raw):
        for k, block in enumerate(spin):
            assert len(block) == len(result.eigenvalues_ha[s][k])
            assert np.min(block) >= 0
            np.testing.assert_allclose(np.sum(block, axis=1), 1, atol=1e-10, rtol=0)
            total += (2 / result.nspin) * result.k_weights[k] * np.sum(block)
        target = result.dos if result.nspin == 1 else (result.dos_alpha, result.dos_beta)[s]
        assert np.all(abs(curves[s].sum(axis=0) - target) <= 1e-10 * np.maximum(1, target))
    assert np.all(abs(curves.sum(axis=(0, 1)) - result.dos) <= 1e-10 * np.maximum(1, result.dos))
    return total


def test_compute_complex_mesh_cap_and_ownership():
    from test_gpw import hydrogen

    frame = hydrogen()
    method = atv.gpw.GpwDft([atv.gpw.Kind(1, "DZVP-MOLOPT-GTH", "GTH-PBE-q1")], 80, "PBE")
    method.set_k_points(atv.gpw.KPointList([(0, 0, 0), (0.25, 0, 0)], weights=[1, 3]))
    method.build(frame)
    dos = atv.gpw.Dos()
    dos.set_k_points(None)
    assert not dos.shell_projection
    plain = dos.compute(method, frame)
    assert not plain.shell_dos and not plain.shell_weights and not plain.shell_channels
    dos.set_shell_projection(True)
    dos.set_n_bands(2)
    dos.set_energy_axis(101, (-1, 1))
    result = dos.compute(method, frame)
    assert result.k_weights == [0.25, 0.75]
    assert result.shell_channels == [[1, 0], [1, 1]]
    np.testing.assert_allclose(
        result.eigenvalues_ha, [[row[:2] for row in plain.eigenvalues_ha[0]]], atol=1e-10, rtol=0
    )
    assert _closure(result) == pytest.approx(4, rel=1e-10)
    dos.set_n_bands(None)
    assert dos.compute(method, frame).n_bands > 2
    assert result.n_bands == 2
    with pytest.raises(AttributeError):
        result.shell_weights = []
    method.set_max_iter(1)
    method.build(frame)
    with pytest.raises(RuntimeError, match="converged"):
        dos.compute(method, frame)


def _blocks(energies):
    # Limit the spread of the entire block, avoiding chained near-degeneracies.
    assert np.all(np.diff(energies) >= 0)
    start = 0
    for i, energy in enumerate(energies):
        if energy - energies[start] > 1e-7:
            yield slice(start, i)
            start = i
    yield slice(start, len(energies))


def test_compute_silica_shell_traces():
    # CP2K 2026.2 Quickstep ENERGY, periodic XYZ, UKS CORE guess,
    # Multiplicity 1, Broyden mixing (alpha=0.4, NBROYDEN=12, EPS_DIIS=1e-14),
    # STANDARD diagonalization, EPS_SCF 1e-10, EPS_EIGVAL 1e-8,
    # ADDED_MOS -1. Same cell, kinds, PBE, analytic CORE_PPL,
    # EPS_DEFAULT and single density grid as below. PRINT/DOS NLUMO -1,
    # PDOS COMPONENTS FALSE. Rows in MO order, alpha then beta.
    # MO NDIGITS 12 energies [Ha] followed by Si, O .pdos Total,s,p,d.
    pin = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference" / "gpw_pdos_1.npy")
    bohr = 1 / 1.8897261245650618
    xyz = np.array([[8, 8, 8], [8, 8, 5], [8, 8, 11]]) * bohr
    numbers = [14, 8, 8]
    length = 16 * bohr
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(length)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    atoms.insert("mass", np.where(np.array(numbers) == 14, 28.085, 15.999))
    for axis, x in zip("xyz", np.asarray(xyz).T, strict=True):
        atoms.insert(axis, x.copy())
    frame["atoms"] = atoms
    method = atv.gpw.GpwDft(
        [atv.gpw.Kind(14, "DZVP-MOLOPT-GTH", "GTH-PBE-q4"), atv.gpw.Kind(8, "DZVP-MOLOPT-GTH", "GTH-PBE-q6")],
        400,
        "PBE",
    )
    method.set_grid(1, 40)
    method.set_local_pp_on_grid(False)
    method.set_eps_default(1e-12)
    method.set_lindep_threshold(1e-8)
    method.set_convergence(1e-10, residual=1e-10)
    method.set_max_iter(200)
    method.set_spin(8, 8)
    method.set_k_points(atv.gpw.KPointList([(0.0, 0.0, 0.0)], weights=[1.0]))
    method.build(frame)
    dos = atv.gpw.Dos()
    dos.set_k_points(None)
    dos.set_shell_projection(True)
    result = dos.compute(method, frame)

    assert result.nspin == 2 and result.n_kpts == 1 and result.n_bands == 39
    assert _closure(result) == pytest.approx(78, rel=1e-10)
    order = [result.shell_channels.index([z, angular]) for z in (14, 8) for angular in range(3)]
    for s in range(2):
        levels = result.eigenvalues_ha[s][0]
        weights = np.array(result.shell_weights[s][0])[:, order]
        groups = list(_blocks(pin[s, :, 0]))
        assert list(_blocks(levels)) == groups
        for group in groups:
            parts = weights[group].sum(axis=0).reshape(2, 3)
            values = np.column_stack([parts.sum(axis=1), parts])
            np.testing.assert_allclose(values.ravel(), pin[s, group, 1:].sum(axis=0), rtol=0, atol=1e-5)
            assert parts.sum() == pytest.approx(group.stop - group.start, rel=1e-10)
