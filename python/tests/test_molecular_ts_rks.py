"""Molecular post-PBE TS energies and atomic properties."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_HF")

# PySCF 2.15.1 RKS.kernel, neutral singlet PBE/STO-3G, conventional ERIs,
# level 3, small_rho_cutoff=0, energy/gradient 1e-11/1e-10, coordinates in Bohr.
# HORTON 2.3.5 (py312h25a0e75_1, module reports 2.3.0) HirshfeldWPart
# volume_ratios from eval_rho on the signed grid, fine neutral atoms, seed 0,
# local=False, lmax=3. libMBD 0.16.0 scale_with_ratio C6 and get_ts_energy
# (Fermi, 0.94, 20). The final three fields are E_KS, E_TS and their sum [Ha].
WATER = (
    [8, 1, 1, 8, 1, 1],
    [
        [0.1, 0.3, -0.4],
        [1.82, 0.58, 0.03],
        [-0.58, 1.96, -0.86],
        [5.55, 0.7, 0.61],
        [6.83, 1.4, -0.43],
        [5.62, -1.09, 0.21],
    ],
    [
        0.2836489899795331,
        0.3928502544984525,
        0.34656680836912135,
        0.2930052425736948,
        0.34695532652170286,
        0.3588519639987418,
    ],
    [
        1.2551252924559844,
        1.003153595986743,
        0.7807055923105354,
        1.339292325940448,
        0.7824569909115795,
        0.8370357584274029,
    ],
    -150.46502572324937,
    -0.00030400341528296623,
    -150.46532972666466,
)
METHANOL = (
    [6, 8, 1, 1, 1, 1, 6, 8, 1, 1, 1, 1],
    [
        [0.02, 0.18, 0.1],
        [2.61, 0.53, 0.48],
        [-0.84, 1.89, -0.25],
        [-0.38, -1.16, -1.51],
        [-0.93, -0.36, 1.84],
        [3.38, -1.1, 0.72],
        [0.02, 0.18, 7.1],
        [2.61, 0.53, 7.48],
        [-0.84, 1.89, 6.75],
        [-0.38, -1.16, 5.49],
        [-0.93, -0.36, 8.84],
        [3.38, -1.1, 7.72],
    ],
    [
        0.48884046862748287,
        0.36995158481974527,
        0.5164670538488383,
        0.5142610517512441,
        0.5657030679970714,
        0.39916597927294356,
        0.4879369681527558,
        0.3627574684109722,
        0.5187742505438064,
        0.5506495103003782,
        0.5171115067010266,
        0.3956823405181974,
    ],
    [
        11.13576917558587,
        2.1350811317260026,
        1.7337984151234425,
        1.719018790763923,
        2.0801297474184444,
        1.035667613558032,
        11.094643795878818,
        2.0528505018518244,
        1.7493236996773724,
        1.9708967407613014,
        1.7381280173569382,
        1.0176693448867318,
    ],
    -228.03590666731213,
    -0.0015767671440451458,
    -228.0374834344562,
)


def _frame(numbers, bohr, style="electronic"):
    frame = molpy.Frame()
    frame.meta["units_style"] = style
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    atoms.insert("mass", np.array([{1: 1.008, 6: 12.011, 8: 15.999}[z] for z in numbers]))
    for axis, column in zip("xyz", np.asarray(bohr).T, strict=True):
        atoms.insert(axis, column / 1.8897261245650618)
        atoms.insert("f" + axis, np.arange(len(numbers), dtype=float) + 0.125)
    frame["atoms"] = atoms
    return frame


def _reference():
    ks = atv.scf.RKS("STO-3G", "PBE", tol=1e-11, max_iter=150)
    ks.set_convergence(1e-11, residual=1e-10)
    ks.set_grid("Fine")
    return ks


def test_constructor_exposes_read_only_damping():
    ts = atv.scf.TkatchenkoScheffler(_reference(), sr=0.88, damping=1.0)
    assert ts.sr == 0.88
    assert ts.damping == 1.0
    for name in ("sr", "damping"):
        with pytest.raises(AttributeError):
            setattr(ts, name, 2.0)


def test_constructor_selects_reference_and_preserves_result_contract():
    rhf = atv.scf.TkatchenkoScheffler(rhf=atv.scf.RHF("STO-3G"), sr=0.94, damping=20.0)
    rks = atv.scf.TkatchenkoScheffler(ks=_reference(), sr=0.94, damping=20.0)
    frame = _frame([1, 1], [[0, 0, 0], [0, 0, 1.4]])
    rhf.calc_forces(frame)
    saved = rhf.correction.energy
    assert rhf.calc_volumes(frame).shape == (2,)
    assert rhf.correction.energy == saved
    with pytest.raises(ValueError, match="RHF"):
        rks.calc_volumes(frame)
    rks.calc_energy(frame)
    assert rks.correction.energy == pytest.approx(rks.correction_ha * 27.211386245988, abs=1e-12, rel=0)
    assert rks.correction.forces.size == rks.correction.fixed_forces.size == 0
    forces = rks.calc_forces(frame)
    assert forces.shape == rks.correction.forces.shape == rks.correction.fixed_forces.shape == (2, 3)
    with pytest.raises(RuntimeError, match="atoms"):
        rks.calc_forces(molpy.Frame())
    with pytest.raises(RuntimeError, match="successful"):
        _ = rks.correction
    with pytest.raises(ValueError, match="RKS"):
        rhf.calc_energy(frame)
    assert rhf.correction.energy == saved


def test_calc_energy_hydrogen_volume_derivatives():
    # Tkatchenko & Scheffler, PRL 102, 073005 (2009). For H2 at damping 1,
    # E = -6.5 v1 v2 f / r^6, with scaled hydrogen radii 3.1 v^(1/3) Bohr.
    r = 1.4
    ts = atv.scf.TkatchenkoScheffler(_reference(), 0.88, 1.0)
    ts.calc_energy(_frame([1, 1], [[0, 0, 0], [0, 0, r]]))
    v = ts.volume_ratios
    radii = 3.1 * np.cbrt(v)
    t = r / (0.88 * radii.sum())
    f = 1 / (1 + np.exp(1 - t))
    energy = -6.5 * v.prod() * f / r**6
    expected = energy / v * (1 - t * (1 - f) * radii / (3 * radii.sum()))
    np.testing.assert_allclose(ts.volume_derivatives_ha, expected, atol=1e-12, rtol=0)


def test_calc_energy_failure_is_local_to_ts():
    ks = _reference()
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    other = atv.scf.TkatchenkoScheffler(ks, 0.88, 1.0)
    frame = _frame([1, 1], [[0, 0, 0], [0, 0, 1.4]])
    ts.calc_energy(frame)
    other.calc_energy(frame)
    saved = other.correction_ha
    with pytest.raises(RuntimeError, match="atoms"):
        ts.calc_energy(molpy.Frame())
    assert other.correction_ha == saved
    ks.calc_energy(frame)
    for name in ("correction_ha", "volume_ratios", "c6", "volume_derivatives_ha"):
        with pytest.raises(RuntimeError, match="successful"):
            getattr(ts, name)
    ts.calc_energy(frame)
    assert ts.correction_ha < 0


@pytest.mark.parametrize("pin", [WATER, METHANOL], ids=["water", "methanol"])
def test_calc_energy(pin):
    numbers, xyz, ratios, c6, bare, correction, total = pin
    frame = _frame(numbers, xyz)
    ks = _reference()
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    result = ts.calc_energy(frame)
    assert result.converged and result.iterations == ks.iterations()
    assert ks.energy() == pytest.approx(bare, abs=1e-8, rel=0)
    assert ts.correction_ha == pytest.approx(correction, abs=1e-8, rel=0)
    assert result.energy_ha == pytest.approx(total, abs=1e-8, rel=0)
    np.testing.assert_allclose(ts.volume_ratios, ratios, atol=1e-7, rtol=0)
    np.testing.assert_allclose(ts.c6, c6, atol=0, rtol=1e-7)
    for key in ("energy", "energy_electronic"):
        assert frame.meta[key] == pytest.approx(result.energy_ha * 27.211386245988, abs=1e-10, rel=0)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], np.arange(len(numbers)) + 0.125)


def test_calc_energy_retains_reference_and_owns_results():
    ts = atv.scf.TkatchenkoScheffler(_reference(), 0.94, 20.0)
    gc.collect()
    numbers, xyz = WATER[:2]
    original = _frame(numbers, xyz, "real")
    first = ts.calc_energy(original)
    assert original.meta["energy"] == pytest.approx(first.energy_ha * 27.211386245988 * 23.060547830619, abs=1e-8)
    saved = ts.volume_ratios
    displaced = np.array(xyz)
    displaced[1, 0] += 0.1
    assert ts.calc_energy(_frame(numbers, displaced)).energy_ha != pytest.approx(first.energy_ha)
    np.testing.assert_allclose(saved, WATER[2], atol=1e-7, rtol=0)
    assert not np.shares_memory(saved, ts.volume_ratios)
    assert ts.calc_energy(original).energy_ha == pytest.approx(first.energy_ha, abs=1e-10, rel=0)


def test_calc_energy_discards_failed_solve():
    ks = _reference()
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    ts.calc_energy(_frame(*WATER[:2]))
    ks.set_max_iter(1)
    frame = _frame(*METHANOL[:2])
    frame.meta["energy"] = 42.0
    with pytest.raises(RuntimeError, match="converged"):
        ts.calc_energy(frame)
    assert frame.meta["energy"] == 42.0
    for name in ("volume_ratios", "c6", "volume_derivatives_ha", "correction_ha"):
        with pytest.raises(RuntimeError, match="successful"):
            getattr(ts, name)
