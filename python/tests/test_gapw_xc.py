"""Restricted one-center PBE on frozen spin-summed projections."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_gapw_augmentation import projected_frame, water

skip_module_unless("ATV_BUILD_GPW")

REFERENCE = Path(__file__).resolve().parents[2] / "tests/data/reference"


@pytest.mark.parametrize("points", [80, 160, 320])
@pytest.mark.parametrize("via_gpw", [False, True])
def test_calc_energy_pbe_frozen_water(points, via_gpw):
    # CP2K 2026.2 (9e9476c), DZVP-ALL/ALL restricted GAPW PBE, GC_SIMPLE x 302,
    # 600/60 Ry, EPS_SCF 1e-10. Geometry, cutoffs and compact phase convention
    # in tests/cpu/gpw/internal/test_gapw_xc.cpp. Final calculate_vxc_atom
    # exc1, exc_h/s, density contractions and prj_gather matrix increments.
    base = np.load(REFERENCE / "gapw_water.npy")
    hartree, other, _, _ = water(base)
    data = np.load(REFERENCE / "gapw_xc.npy")
    nk, atoms = map(int, data[:2])
    assert nk == len(hartree.kinds)
    pos = 2 + sum(3 + 2 * len(kind.shells) for kind in hartree.kinds)
    sizes = [sum(2 * ell + 1 for ell, _ in kind.shells) for kind in hartree.kinds]
    np.testing.assert_array_equal(data[2:pos], base[4 : pos + 2])
    for _ in range(3):
        grid, total = data[pos : pos + 2]
        pos += 2
        rows, numbers = [], []
        expected = []
        for _ in range(atoms):
            k, eh, es, th, ts = data[pos : pos + 5]
            pos += 5
            i, j = np.tril_indices(sizes[int(k) - 1])
            end = pos + 4 * len(i)
            dh, ds, vh, vs = data[pos:end].reshape(4, -1)
            pos = end
            numbers.append(hartree.kinds[int(k) - 1].atomic_number)
            rows.append([np.full_like(i, len(numbers)), i, j, dh, ds])
            expected.append(([eh, es, eh - es, th, ts, th - ts], dh, ds, vh, vs, 1 + (i != j)))
        if grid == points:
            break
    assert grid == points
    frame = projected_frame(numbers, rows)
    if points == 160:
        for name in ("hard", "soft"):
            np.testing.assert_allclose(frame["gapw"][name], other["gapw"][name], atol=1e-9, rtol=0)
    if via_gpw:
        dft = atv.gpw.GpwDft([], 600, "PBE", density_treatment="GAPW")
        dft.set_gapw_augmentation(hartree.kinds, radial_points=points, term=atv.gpw.GapwTerm.pbe_xc)
        dft.build(frame)
        result = dft.calc_energy(frame)
        assert result.iterations == 0 and not result.converged
        assert not result.gapw_centers
        assert dft.last_result.xc_centers[0].v_h == result.xc_centers[0].v_h
        dft.set_gapw_augmentation(hartree.kinds)
        assert not dft.last_result.xc_centers
        with pytest.raises(RuntimeError, match="build"):
            dft.calc_energy(frame)
        actual = result.energy_ha
        centers = result.xc_centers
    else:
        method = atv.gpw.GapwAugmentation(hartree.kinds, points, term=atv.gpw.GapwTerm.pbe_xc)
        assert method.term == atv.gpw.GapwTerm.pbe_xc
        actual = method.calc_energy(frame)
        assert not method.centers
        centers = method.xc_centers
    assert actual == pytest.approx(total, abs=1e-5, rel=0)
    assert frame.meta["energy"] == pytest.approx(total * 27.211386245988, abs=3e-4, rel=0)
    for c, (pins, dh, ds, vh, vs, mult) in zip(centers, expected, strict=True):
        th = (mult * dh) @ c.v_h
        ts = (mult * ds) @ c.v_s
        np.testing.assert_allclose([c.e_h, c.e_s, c.e_h - c.e_s, th, ts, th - ts], pins, atol=1e-5, rtol=0)
        np.testing.assert_allclose([c.v_h, c.v_s], [vh, vs], atol=1e-5, rtol=0)


def test_calc_energy_pbe_cancels_equal_projections_and_preserves_snapshot():
    hartree, frame, _, _ = water(np.load(REFERENCE / "gapw_water.npy"))
    method = atv.gpw.GapwAugmentation(hartree.kinds, term=atv.gpw.GapwTerm.pbe_xc)
    frame.meta["energy"] = -97.5
    frame["gapw"]["soft"] = np.array(frame["gapw"]["hard"])
    assert method.calc_energy(frame) == 0
    first = method.xc_centers
    for c in first:
        assert c.e_h == c.e_s < 0
        np.testing.assert_array_equal(c.v_h, c.v_s)
        assert np.any(np.asarray(c.v_h) != 0)
    with pytest.raises(AttributeError):
        first[0].v_s = []
    frame["atoms"]["tag"] = np.array([1, 3, 2], dtype=np.int32)
    assert method.calc_energy(frame) == 0
    assert method.xc_centers[1].v_h == first[2].v_h
    frame["gapw"]["soft"] = np.full(len(frame["gapw"]["soft"]), np.nan)
    with pytest.raises(ValueError, match="finite"):
        method.calc_energy(frame)
    assert method.xc_centers[1].v_h == first[2].v_h
    assert frame.meta["energy"] == -97.5
