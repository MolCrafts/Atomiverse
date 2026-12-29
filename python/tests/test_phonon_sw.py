"""Stillinger-Weber forces and finite-displacement phonons of diamond Si."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# Stillinger & Weber, Phys. Rev. B 31, 5262 (1985), Si.sw (2007-06-11).
# ε=2.1683 eV, σ=2.0951 Å, rc=1.8σ, A=7.049556277, B=0.6022245584,
# λ=21, γ=1.2, cos θ0=-0.333333333333. The cubic edge puts the nearest
# bond at the radial minimum. Offline, differentiate the scalar energy on
# the four-leg diamond graph by complex step (1e-24 Å). Symmetrize central
# force differences at ±0.001 Å, then project onto normalized cell signs
# (-1)^(2q·cell) before diagonalization (28.085 u, CODATA 2014).
EDGE = 5.430949778405214


def diamond(repeats=1):
    fcc = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]])
    basis = np.vstack([fcc, fcc + 1]) / 4 + 0.125
    cells = np.indices((repeats,) * 3).reshape(3, -1).T
    xyz = (cells[:, None, :] + basis).reshape(-1, 3) * EDGE
    unit = molpy.Frame()
    unit.meta["units_style"] = "metal"
    unit.box = molpy.Box.cube(repeats * EDGE)
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("atomic_number", np.full(len(xyz), 14, dtype=np.uint32))
    atoms.insert("mass", np.full(len(xyz), 28.085))
    unit["atoms"] = atoms
    return unit


@needs_neighbor
def test_displaced_si_force_source():
    frame = diamond(2)
    x = np.array(frame["atoms"]["x"])
    x[0] += 0.001
    frame["atoms"].insert("x", x)
    sw = atv.potentials.StillingerWeber("Si")
    driver = atv.Evaluate(units="metal").set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(-277.5423911413699, rel=1e-8, abs=0)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    forces = np.column_stack([atoms["f" + key] for key in "xyz"])[order]
    np.testing.assert_allclose(
        forces[[0, 1, 4], 0],
        [-0.017706668342766473, -0.00028280932889871135, 0.004570376595569468],
        rtol=1e-8,
        atol=0,
    )


@needs_neighbor
def test_run_retains_sw_and_preserves_unit():
    unit = diamond()
    before = {key: np.array(unit["atoms"][key]) for key in ("x", "y", "z", "atomic_number", "mass", "tag")}
    driver = atv.vibration.Phonon(2, 2, 2)
    sw = atv.potentials.StillingerWeber("Si")
    driver.set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    del sw
    gc.collect()
    result = driver.run(unit)
    # On-site, second neighbour (angle only), first neighbour, in cell/basis/xyz order.
    assert result.hessian.shape == (192, 192)
    np.testing.assert_allclose(
        result.hessian[0, [0, 3, 4, 12, 13]],
        [17.706668342766474, 0.28248675336464635, 0.14124327889505162, -4.567910484721583, -2.8729919524703784],
        rtol=1e-8,
        atol=0,
    )
    np.testing.assert_allclose(result.hessian[0, 1:3], 0, atol=1e-10)
    np.testing.assert_allclose(driver.run(unit).hessian, result.hessian, rtol=0, atol=1e-10)
    for key, column in before.items():
        np.testing.assert_array_equal(unit["atoms"][key], column)
    np.testing.assert_array_equal(unit.box.matrix, EDGE * np.eye(3))
    with pytest.raises(RuntimeError, match="before the first run"):
        driver.set_evaluator(atv.potentials.StillingerWeber("Si"))


@needs_neighbor
def test_compute_si_gamma_and_boundaries():
    unit = diamond()
    driver = atv.vibration.Phonon(2, 2, 2)
    sw = atv.potentials.StillingerWeber("Si")
    driver.set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    path = atv.vibration.PhononDispersion()
    path.set_qfrac([[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5]])
    bands = path.compute(driver.run(unit), unit).frequencies_cm
    np.testing.assert_allclose(
        bands[:, [3, -1]],
        [
            [221.88493530690727, 594.8351859645279],
            [144.65674456609608, 562.5765041806246],
            [156.89632955135542, 559.286537040749],
            [156.89632955134505, 559.2865370407969],
        ],
        rtol=1e-8,
        atol=0,
    )


@needs_neighbor
def test_set_evaluator_preserves_pair_only():
    driver = atv.vibration.Phonon(2, 2, 2)
    sw = atv.potentials.StillingerWeber("Si", threebody=False)
    driver.set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    # The second neighbours at a/sqrt(2) are outside the pair cutoff.
    np.testing.assert_allclose(driver.run(diamond()).hessian[:3, 3:6], 0, atol=1e-10)


@pytest.mark.parametrize("short", [False, pytest.param(True, marks=needs_neighbor)])
def test_run_requires_full_sw_cutoff(short):
    driver = atv.vibration.Phonon(2, 2, 2)
    sw = atv.potentials.StillingerWeber("Si")
    driver.set_evaluator(sw)
    if short:
        driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff - 0.01, 0.3))
    with pytest.raises(RuntimeError, match="interaction cutoff" if short else "NeighborList"):
        driver.run(diamond())
