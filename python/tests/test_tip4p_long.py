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
# zero special weights, kspace_style pppm/tip4p 1e-6, mesh 32 32 96,
# order 5 gewald .4 diff ik slab 3, thermo_modify norm no, run 0.
# Films 0 (tilted) and 2 (crossing), padding 3. Each row stores unwrapped
# input xyz by tag, energy and gather_atoms f.
# Native slabcorr adds to energy_1, absent from thermo pe. Use native evdwl
# + ecoul and ordinary PPPM elong with M placed from the unwrapped O,H,H
# coordinates. Verified against the analytic slab increment over a padded cell.
_FILMS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pppm_tip4p_slab.npy")[[0, 2], 1]


@pytest.mark.parametrize("row", _FILMS, ids=["tilted", "crossing"])
def test_evaluate_tip4p_slab(row):
    xyz = row[:18].reshape(6, 3)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(20, pbc=[True, True, False])
    rows = np.array([4, 0, 2, 5, 3, 1])
    atoms = molpy.Block()
    atoms.insert("tag", (rows + 1).astype(np.int32))
    atoms.insert("type_id", np.array([1, 2, 2] * 2, dtype=np.uint64)[rows])
    atoms.insert("charge", np.array([-1.04, 0.52, 0.52] * 2)[rows])
    atoms.insert("mass", np.array([15.9994, 1.008, 1.008] * 2)[rows])
    for k, v in zip("xyz", xyz[rows].T, strict=True):
        atoms.insert(k, v.copy() if k == "z" else v % 20)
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
    mesh = atv.longrange.KSpacePPPMTip4p(pair, [32, 32, 96], slab_factor=3)
    assert mesh.slab_factor == 3
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.neighbor_cutoff(), 1.0))
    sim.set_evaluator(pair)
    sim.set_evaluator(mesh)
    sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(frame.meta["energy"], row[18], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.ravel(), row[19:], rtol=1e-8, atol=0)
