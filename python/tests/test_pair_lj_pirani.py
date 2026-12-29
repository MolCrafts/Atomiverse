"""Improved Lennard-Jones energy, force and extensive pair virial."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


def _frame(xyz, types):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(24.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for axis, col in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, col.copy())
    atoms.insert("type_id", np.array(types, dtype=np.uint64))
    atoms.insert("tag", np.arange(1, len(types) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(types)))
    frame["atoms"] = atoms
    return frame


def _check(frame, pair, energy, forces, virial):
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
    sim.set_evaluator(pair)
    sim.run(frame)
    atoms = frame["atoms"]
    f = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    got = np.r_[
        frame.meta["energy"], frame.meta["energy_pair"], f[np.argsort(atoms["tag"])].ravel(), frame.meta["stress"]
    ]
    np.testing.assert_allclose(got, np.r_[energy, energy, forces, virial], rtol=1e-8, atol=0)


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, periodic 24 cube, mass 1,
# pair_style lj/pirani 9, pair_coeff rows below with type IDs +1, neighbor 0.3 bin,
# thermo_modify norm no, run 0. pe = epair, fx fy fz by ID, volume times
# compute pressure NULL pair (xx yy zz xy xz yz). Shifting changes only pe and epair.
@pytest.mark.parametrize("shift, energy", [(False, -2.029040269719176), (True, -1.8486228108546552)])
def test_typed_periodic_pair(shift, energy):
    frame = _frame([(0.25, 4, 5), (23.25, 4.375, 5.125), (1.375, 4.25, 4.625), (0.5, 5.375, 5.625)], [0, 1, 0, 1])
    pair = atv.potentials.pair.LJPirani(
        {
            (0, 0): [4, 8, 6, 1, 1.25],
            (1, 0): [3.5, 7.25, 4.5, 1.1, 0.85, 2.1],
            (1, 1): [4, 6, 6, 1.05, 1.4, 3.5],
        },
        9,
        shift=shift,
    )
    assert pair.cutoff == 9
    _check(
        frame,
        pair,
        energy,
        [
            3.7250409477979467,
            1.0122506182753128,
            -0.6459662285522936,
            -0.5429656977223941,
            0.6689626721741919,
            0.27579329191943064,
            -2.8562172752180106,
            -0.3159487726776605,
            1.1231995308190925,
            -0.3258579748575421,
            -1.3652645177718439,
            -0.7530265941862295,
        ],
        [
            -2.7517432306122553,
            -1.7053649030403766,
            -0.8573672839336233,
            -1.3657211708795172,
            0.7995495317054919,
            -0.6511891998315054,
        ],
    )
