"""Local split evaluator contracts for implicit TIP4P."""

import math
from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_KSPACE")

import atomiverse as atv
import molpy
from atomiverse import longrange


def test_pair_reach_and_required_partner():
    pair = atv.potentials.pair.LJCutTip4pLong(1, 2, 0.15, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    assert pair.neighbor_cutoff() == pytest.approx(6.3)
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(6.3, 0.1))
    driver.set_evaluator(pair)
    with pytest.raises(RuntimeError, match="reciprocal-space partner"):
        driver.build()


def test_build_rejects_different_site_geometry():
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(6.3, 0.1))
    driver.set_evaluator(atv.potentials.pair.LJCutTip4pLong(1, 2, 0.15, 0.9572, 1.8, 1, 3, 5, 6, 0.4))
    other = atv.potentials.pair.LJCutTip4pLong(1, 2, 0.1, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    driver.set_evaluator(longrange.KSpacePPPMTip4p(other, [16] * 3))
    with pytest.raises(RuntimeError, match="charge site mismatch"):
        driver.build()


def test_md_run_requires_charges_for_borrowed_terms():

    driver = atv.md.MD(dt=0.001, device="cpu", units="lj")
    pair = atv.potentials.pair.LJCutTip4pLong(1, 2, 0.15, 0.9572, 1.8, 1, 3, 5, 6, 0.4)
    driver.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 0.1))
    driver.set_evaluator(pair)
    driver.set_evaluator(longrange.KSpacePPPMTip4p(pair, [16] * 3))
    del pair
    with pytest.raises(RuntimeError, match="requires charges"):
        driver.run(molpy.Frame(), 0)


# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, boundary p p f,
# pair_style lj/cut/tip4p/long 1 2 1 1 .15 8 8, pair_modify table 0 shift yes,
# zero special weights, kspace_style pppm/tip4p 1e-6, mesh 32 32 32*f,
# order 5 gewald .4 diff ik slab f, thermo_modify norm no, run 0.
# Each row stores unwrapped input xyz by tag, energy and gather_atoms f.
# Native slabcorr adds to energy_1, absent from thermo pe. Use native evdwl
# + ecoul and ordinary PPPM elong with M placed from the unwrapped O,H,H
# coordinates. Verified against the analytic slab increment over a padded cell.
_FILMS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pppm_tip4p_slab.npy")
_PADDING = (2, 3, 4, 6)


def _film_result(xyz, factor, *, control=False, md=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([20, 20, 20 * factor]) if control else molpy.Box.cube(20, pbc=[True, True, False])
    rows = np.array([4, 0, 2, 5, 3, 1])
    atoms = molpy.Block()
    atoms.insert("tag", (rows + 1).astype(np.int32))
    atoms.insert("type_id", np.array([1, 2, 2] * 2, dtype=np.uint64)[rows])
    atoms.insert("charge", np.array([-1.04, 0.52, 0.52] * 2)[rows])
    atoms.insert("mass", np.array([15.9994, 1.008, 1.008] * 2)[rows])
    for k, v in zip("xyz", xyz[rows].T, strict=True):
        atoms.insert(k, v.copy() if k == "z" else v % 20)
        atoms.insert("v" + k, np.zeros(6))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    index = np.argsort(rows).astype(np.uint64)
    bonds.insert("atomi", index[[0, 0, 3, 3]])
    bonds.insert("atomj", index[[1, 2, 4, 5]])
    bonds.insert("type_id", np.zeros(4, dtype=np.uint64))
    frame["bonds"] = bonds
    pair = atv.potentials.pair.LJCutTip4pLong(
        1,
        2,
        0.15,
        0.9572,
        math.radians(104.52),
        0.000466,
        3.15365,
        8,
        8,
        0.4,
        lj_weights=(0, 0, 0),
        coul_weights=(0, 0, 0),
    )
    padding = None if control else factor
    mesh = atv.longrange.KSpacePPPMTip4p(pair, [32, 32, 32 * factor], slab_factor=padding)
    assert mesh.slab_factor == padding
    sim = atv.md.MD(dt=0.001, device="cpu", units="lj") if md else atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 1.0))
    sim.set_evaluator(pair)
    sim.set_evaluator(mesh)
    if md:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    return frame.meta["energy"], forces


@pytest.mark.parametrize("film", _FILMS, ids=["tilted", "translated", "crossing", "planar"])
def test_evaluate_tip4p_slab_padding(film):
    energies = []
    for factor, row in zip(_PADDING, film, strict=True):
        xyz = row[:18].reshape(6, 3)
        energy, forces = _film_result(xyz, factor)
        energies.append(energy)
        np.testing.assert_allclose(energy, row[18], rtol=1e-8, atol=0)
        expected = row[19:].reshape(6, 3)
        if np.ptp(xyz[:, 2]) == 0:
            np.testing.assert_allclose(forces[:, 2], 0, atol=1e-12)
            forces, expected = forces[:, :2], expected[:, :2]
        np.testing.assert_allclose(forces, expected, rtol=1e-8, atol=0)
    # Spacing is fixed as the periodic replicas move farther apart.
    errors = np.abs(np.array(energies[:-1]) - energies[-1])
    assert errors[0] > errors[1] > errors[2]


def test_md_tip4p_slab_distributes_normal_force():
    row = _FILMS[0, 1]
    xyz = row[:18].reshape(6, 3)
    energy, forces = _film_result(xyz, 3, md=True)
    np.testing.assert_allclose(energy, row[18], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.ravel(), row[19:], rtol=1e-8, atol=0)
    periodic, base = _film_result(xyz, 3, control=True)
    # Differentiate the neutral dipole at fixed molecular geometry parameters.
    b = 0.15 / (0.9572 * math.cos(math.radians(104.52) / 2))
    effective = (1 - b) * np.array([-1.04, 0.52, 0.52] * 2)
    dipole = effective @ xyz[:, 2]
    scale = 4 * math.pi / (8000 * 3)
    np.testing.assert_allclose(energy - periodic, 0.5 * scale * dipole**2, rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces[:, :2] - base[:, :2], 0, atol=1e-12)
    np.testing.assert_allclose(forces[:, 2] - base[:, 2], -scale * dipole * effective, rtol=1e-8, atol=0)
