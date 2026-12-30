"""Frozen projected densities and isolated one-center energy of water."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")


def water(data):
    """Decode the flat float64 fixture. Each atom has eight pins and two lower triangles."""
    values = iter(data)
    energy, alpha, nk, natom = (next(values) for _ in range(4))
    kinds = []
    for _ in range(int(nk)):
        z, az, ns = (next(values) for _ in range(3))
        shells = [(int(next(values)), next(values)) for _ in range(int(ns))]
        kinds.append(atv.gpw.GapwKind(int(z), shells, z, az, alpha, 2))
    numbers, expected, rows = [], [], []
    for tag in range(1, int(natom) + 1):
        kind = kinds[int(next(values)) - 1]
        numbers.append(kind.atomic_number)
        expected.append([next(values) for _ in range(8)])
        i, j = np.tril_indices(sum(2 * ell + 1 for ell, _ in kind.shells))
        rows.append([np.full_like(i, tag), i, j, [next(values) for _ in i], [next(values) for _ in i]])
    assert next(values, None) is None
    return atv.gpw.GapwAugmentation(kinds), projected_frame(numbers, rows), energy, np.array(expected)


def projected_frame(numbers, rows):
    """Attach tagged primitive projection triangles to the water frame."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(10)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("tag", np.arange(1, len(numbers) + 1, dtype=np.int32))
    for key in "xyz":
        atoms.insert(key, np.zeros(len(numbers)))
    frame["atoms"] = atoms
    block = molpy.Block()
    for key, col in zip(("tag", "i", "j", "hard", "soft"), np.hstack(rows), strict=True):
        block.insert(key, col.astype(np.float64 if key in ("hard", "soft") else np.int32))
    frame["gapw"] = block
    return frame


@pytest.mark.parametrize("via_gpw", [False, True])
def test_calc_energy_frozen_water(via_gpw):
    # CP2K 2026.2 (9e9476c), periodic 10 Å cube. O (5.05,5.02,5.11),
    # H (5.03,5.80,4.53), H (4.94,4.28,4.49) Å. GAPW PBE DZVP-ALL/ALL,
    # FORCE_PAW, GC_SIMPLE 160, Lebedev 302, LMAXN0 2, four grids 600/60 Ry.
    # EPS_DEFAULT/EPSFIT/EPSISO/EPSRHO0 = 1e-12/1e-6/1e-12/1e-10.
    # Atomic guess, diagonalization, Broyden alpha 0.3, EPS_SCF 1e-10.
    # GAPW_1C shell order after o2nindex. Reorder cpc_h/s on both axes
    # from -l..l to 0,+1,-1,... (phases checked on all 302 slm nodes).
    # mp_rho: Qlm_h/s / sqrt(4pi), Q0, Qlm_tot / sqrt(4pi).
    # ecoul_1c: h,z,s,0. Sum checked against GAPW| local Eh, also at EPS_SCF 1e-11.
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/gapw_water.npy"
    method, frame, energy, pins = water(np.load(path))
    if via_gpw:
        dft = atv.gpw.GpwDft([], 600, "PBE", density_treatment="GAPW")
        dft.set_gapw_augmentation(method.kinds, radial_points=160)
        dft.build(frame)
        result = dft.calc_energy(frame)
        assert result.iterations == 0 and not result.converged
        actual = result.energy_ha
        centers = result.gapw_centers
    else:
        actual = method.calc_energy(frame)
        centers = method.centers
    assert actual == pytest.approx(energy, abs=1e-5)
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988, abs=3e-4)
    for center, expected, z in zip(centers, pins, (8, 1, 1), strict=True):
        np.testing.assert_allclose(
            [center.hard, center.soft, center.monopole, center.monopole - z], expected[:4], atol=1e-6, rtol=0
        )
        np.testing.assert_allclose([center.e_h, center.e_z, center.e_s, center.e_0], expected[4:], atol=1e-5, rtol=0)


def test_calc_energy_preserves_total_and_matches_tags():
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/gapw_water.npy"
    method, frame, energy, pins = water(np.load(path))
    frame.meta["energy"] = -97.5
    frame["atoms"]["tag"] = np.array([1, 3, 2], dtype=np.int32)
    assert method.calc_energy(frame) == pytest.approx(energy, abs=1e-5)
    assert frame.meta["energy"] == -97.5
    np.testing.assert_allclose([c.monopole for c in method.centers], pins[[0, 2, 1], 2], atol=1e-6, rtol=0)
    with pytest.raises(AttributeError):
        method.centers[0].hard = 0.0


def test_calc_energy_rejects_nonfinite_projection():
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/gapw_water.npy"
    method, frame, _, _ = water(np.load(path))
    frame["gapw"]["soft"] = np.full(len(frame["gapw"]["soft"]), np.nan)
    with pytest.raises(ValueError, match="finite"):
        method.calc_energy(frame)


def test_gpw_frozen_projection_is_separate_from_smooth_energy():
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/gapw_water.npy"
    augmentation, frame, energy, pins = water(np.load(path))
    hydrogen = atv.gpw.Kind(1, "DZV-GTH-PADE", "GTH-PBE-q1")
    smooth = atv.gpw.GpwDft([hydrogen], 80, "PBE")
    assert smooth.density_treatment == "GPW"
    with pytest.raises(ValueError, match="density_treatment"):
        smooth.build(frame)
    with pytest.raises(ValueError, match="density_treatment"):
        atv.gpw.GpwDft([hydrogen], 80, "PBE", density_treatment="invalid")

    method = atv.gpw.GpwDft([hydrogen], 80, "PBE", density_treatment="GAPW")
    assert method.density_treatment == "GAPW"
    with pytest.raises(ValueError, match="set_gapw_augmentation"):
        method.build(frame)
    method.set_gapw_augmentation(augmentation.kinds)
    frame.meta["energy"] = -97.5
    method.build(frame)
    first = method.calc_energy(frame)
    assert first.energy_ha == pytest.approx(energy, abs=1e-5)
    assert frame.meta["energy"] == -97.5
    with pytest.raises(RuntimeError, match="converged"):
        method.direct_rpa()
    for derivative in (method.calc_forces, method.calc_stress):
        with pytest.raises(RuntimeError, match="Frozen GAPW"):
            derivative(frame)
    frame["gapw"]["hard"] = np.zeros_like(frame["gapw"]["hard"])
    method.calc_energy(frame)
    assert method.last_result.gapw_centers[0].hard == 0
    assert first.gapw_centers[0].hard == pytest.approx(pins[0, 0], abs=1e-6)
    assert frame.meta["energy"] == -97.5
    method.set_gapw_augmentation(augmentation.kinds)
    with pytest.raises(RuntimeError, match="build"):
        method.calc_energy(frame)
