"""Molecular STO-3G density snapshots, Hirshfeld input and cube output."""

import gc

import atomiverse as atv
import molpy.io
import numpy as np
import pytest
from _domains import needs
from test_scf import _ANGSTROM_IN_BOHR, _h2o_libretexts_frame, _make_frame

pytestmark = needs("ATV_BUILD_HF")


def test_density_grid_units_layout_and_lifetime(tmp_path):
    # Input in nm. The grid is always in Angstrom, with density in e/Bohr^3.
    xyz = np.array([[0.125, -0.25, 0.375], [0.235, -0.18, 1.155]])
    frame = _make_frame([1, 1], [1, 1], xyz / 10)
    frame.meta["units_style"] = "nano"
    method = atv.scf.RHF("STO-3G")
    assert method.calc_energy(frame).converged
    shape = (3, 4, 7)
    grid = method.density_grid(frame, shape=shape, padding=0.75)
    assert isinstance(grid, atv.scf.DensityGrid)
    rho = grid.rho
    assert rho.shape == shape and rho.flags.c_contiguous and rho.dtype == np.float64
    np.testing.assert_allclose(grid.origin, xyz.min(axis=0) - 0.75, rtol=0, atol=1e-14)
    np.testing.assert_allclose(grid.lengths, np.ptp(xyz, axis=0) + 1.5, rtol=0, atol=1e-14)
    assert frame.meta["units_style"] == "nano"
    np.testing.assert_array_equal(frame["atoms"]["z"], xyz[:, 2] / 10)

    # Compare both spin channels in the raw AO convention used by the sampler.
    uhf = atv.scf.UHF("STO-3G", 1, 1)
    uhf.set_convergence(1e-12, residual=1e-12)  # Resolve the closed-shell limit before comparing the densities.
    electronic = _make_frame([1, 1], [1, 1], xyz)
    assert uhf.calc_energy(electronic).converged
    other = uhf.density_grid(electronic, shape, 0.75)
    np.testing.assert_allclose(other.rho, rho, rtol=0, atol=1e-12)
    q = atv.scf.hirshfeld_charge(electronic, rho, grid.origin, grid.lengths, beta=[0, 1])
    voxel = np.prod(np.asarray(grid.lengths) * _ANGSTROM_IN_BOHR / shape)
    assert q.sum() == pytest.approx(2 - rho.sum() * voxel, abs=1e-12, rel=0)

    grid.rho.fill(0)
    frame["atoms"]["x"][:] += 1
    method.calc_energy(frame)
    del frame, method
    gc.collect()
    path = tmp_path / "density.cube"
    grid.write_cube(path)
    del grid
    gc.collect()
    cube = molpy.io.read_cube(path)
    assert cube.meta["cube_units"] == "bohr"
    assert tuple(cube["grid"].structural_shape) == shape
    np.testing.assert_array_equal(cube["atoms"]["atomic_number"], [1, 1])
    # molpy uses 0.529177210903 Angstrom/Bohr on import.
    np.testing.assert_allclose(cube.box.origin, xyz.min(axis=0) - 0.75, rtol=1e-10, atol=0)
    np.testing.assert_allclose(cube.box.lengths, np.ptp(xyz, axis=0) + 1.5, rtol=1e-10, atol=0)
    for axis, column in zip("xyz", xyz.T, strict=True):
        np.testing.assert_allclose(cube["atoms"][axis], column, rtol=1e-10, atol=0)
    # Cube samples have six significant digits, with z varying fastest.
    np.testing.assert_allclose(cube["grid"]["density"], rho.ravel(), rtol=5e-6, atol=0)


def test_density_grid_requires_matching_converged_result():
    frame = _make_frame([1], [1], [(0.0, 0.0, 0.0)])
    method = atv.scf.UHF("STO-3G", 1, 0)
    with pytest.raises(RuntimeError, match="calc_energy"):
        method.density_grid(frame, (1, 1, 1), 0)
    assert method.calc_energy(frame).converged
    assert method.density_grid(frame, (1, 1, 1), 0).rho.item() > 0
    for other in (_make_frame([1], [1], [(0.1, 0, 0)]), _make_frame([2], [4], [(0, 0, 0)])):
        with pytest.raises(ValueError, match="geometry"):
            method.density_grid(other, (1, 1, 1), 0)
    with pytest.raises(ValueError, match="n_alpha"):
        method.calc_energy(_make_frame([2], [4], [(0, 0, 0)]))
    with pytest.raises(RuntimeError, match="converged"):
        method.density_grid(frame, (1, 1, 1), 0)

    water = _h2o_libretexts_frame()
    rhf = atv.scf.RHF("STO-3G", max_iter=1)
    assert not rhf.calc_energy(water).converged
    with pytest.raises(RuntimeError, match="converged"):
        rhf.density_grid(water, (2, 2, 2), 1)


def test_density_grid_rejects_other_bases():
    frame = _make_frame([2], [4], [(0, 0, 0)])
    method = atv.scf.RHF("6-31G")
    assert method.calc_energy(frame).converged
    with pytest.raises(ValueError, match="STO-3G"):
        method.density_grid(frame, (2, 2, 2), 1)


def test_density_grid_errors(tmp_path):
    frame = _make_frame([2], [4], [(0, 0, 0)])
    method = atv.scf.RHF("STO-3G")
    method.calc_forces(frame)
    for shape in [(1, 2), (1, 2, 3, 4), (1, 0, 1), (-1, 2, 1), (2**22,) * 3]:
        with pytest.raises(ValueError, match=r"shape|dimensions"):
            method.density_grid(frame, shape, 1)
    for padding in [-1, np.nan, np.inf, np.finfo(np.float64).max]:
        with pytest.raises(ValueError, match="padding"):
            method.density_grid(frame, (2, 2, 2), padding)
    grid = method.density_grid(frame, (2, 2, 2), 1)
    with pytest.raises(RuntimeError, match="open"):
        grid.write_cube(tmp_path / "missing" / "out.cube")


@pytest.mark.parametrize("image", [-1, 0, 1])
def test_density_grid_hirshfeld_uses_same_open_geometry(image):
    # Equivalent representations of H2 must give the same per-atom populations.
    # The total charge alone cannot detect a misplaced proatom.
    direct = _make_frame([1, 1], [1, 1], [(0, 0, 0), (0, 0, 0.75)])
    frame = _make_frame([1, 1], [1, 1], [(0, 0, 0), (0, 0, 0.75 - 20 * image)])
    for key, flag in (("ix", 0), ("iy", 0), ("iz", image)):
        frame["atoms"][key] = np.array([0, flag], dtype=np.int32)
    method = atv.scf.RHF("STO-3G")
    assert method.calc_energy(frame).converged
    grid = method.density_grid(frame, (8, 8, 12), padding=2)
    assert grid.lengths == (4, 4, 4.75)
    args = (grid.rho, grid.origin, grid.lengths)
    expected = atv.scf.hirshfeld_charge(direct, *args, beta=[0, 1])
    actual = atv.scf.hirshfeld_charge(frame, *args, beta=[0, 1])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(frame["atoms"]["iz"], [0, image])
    np.testing.assert_array_equal(frame["atoms"]["z"], [0, 0.75 - 20 * image])


@pytest.mark.parametrize(
    "name,args",
    [
        ("UHF", (5, 5)),
        ("ROHF", (5, 5)),
        ("GHF", (10,)),
        ("RKS", ("LSDA",)),
        ("UKS", (5, 5, "LSDA")),
        ("ROKS", (5, 5, "LSDA")),
    ],
)
def test_closed_shell_neon_density_grid(name, args):
    # All five spatial STO-3G orbitals of Ne are doubly occupied. The sum of
    # spin densities is invariant under orbital and spin rotations, even in
    # the occupied p shell. Sample off the nucleus to include all three p AOs.
    frame = _make_frame([10], [20], np.zeros((1, 3)))
    reference = atv.scf.RHF("STO-3G")
    method = getattr(atv.scf, name)("STO-3G", *args)
    assert reference.calc_energy(frame).converged
    assert method.calc_energy(frame).converged
    shape = (5, 5, 5)
    expected = reference.density_grid(frame, shape, 1.0).rho
    actual = method.density_grid(frame, shape, 1.0).rho
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
