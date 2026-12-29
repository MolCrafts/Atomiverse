"""Typed soft-core Lennard-Jones through the public evaluator slot."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest


def _frame(xyz, types, box, bonds=(), tags=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag(box).tolist()))
    atoms = molpy.Block()
    for key, col in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("mass", np.ones(len(types)))
    atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    if tags is not None:
        atoms.insert("tag", np.asarray(tags, dtype=np.int32))
    frame["atoms"] = atoms
    if len(bonds):
        block = molpy.Block()
        for key, col in zip(("atomi", "atomj"), np.asarray(bonds, dtype=np.uint64).T, strict=True):
            block.insert(key, col.copy())
        block.insert("type_id", np.zeros(len(bonds), dtype=np.uint64))
        frame["bonds"] = block
    return frame


_XYZ = [
    (0.30, 2.20, 3.10),
    (1.33, 2.42, 3.29),
    (1.81, 3.45, 3.07),
    (0.78, 3.63, 4.01),
    (8.19, 2.73, 3.70),
    (8.53, 3.98, 3.25),
    (5.0, 8.0, 8.0),
]
_TYPES = [0, 0, 1, 1, 0, 1, 1]
_KEYS = [(0, 0), (1, 0), (1, 1)]


def _chain():
    return _frame(_XYZ, _TYPES, [9.0, 10.0, 11.0], [(0, 1), (1, 2), (2, 3)], [5, 2, 7, 3, 1, 6, 4])


def _pair(n, shift, lam):
    coeffs = {(0, 0): [0.85, 0.96, lam[0], 2.5], (1, 0): [1.13, 1.04, lam[1]], (1, 1): [0.92, 1.01, lam[2], 2.6]}
    return atv.potentials.pair.LJCutSoft(coeffs, 2.8, alpha=0.5, n=n, shift=shift, special=(0, 0.35, 0.6))


# LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0), units lj, periodic _chain
# in input order, atom_style bond, bond_style zero, special_bonds lj 0 .35 .6.
# pair_style lj/cut/soft n .5 2.8, pair_coeff as in _pair (types +1),
# pair_modify shift as indicated, tail no. run 0 with thermo_modify norm no.
# Columns: n, shift, lambda00/01/11, pe (= evdwl), gather_atoms f, volume
# times compute pressure NULL pair, then d(evdwl)/d(lambda00/01/11) by
# fourth-order differences at h=2e-4 and 1e-4 (one-sided at endpoints).
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/lj_cut_soft.npy")


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize("row", _PINS)
def test_periodic_chain(driver, row):
    n, shift, *lam = row[:5]
    frame = _chain()
    tags = frame["atoms"]["tag"].copy()
    pair = _pair(n, bool(shift), lam)
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
    sim.set_evaluator(pair)
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], np.sort(tags))
    np.testing.assert_allclose(forces[order], row[6:27].reshape(7, 3)[np.argsort(tags)], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], row[27:33], rtol=1e-8, atol=0)
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(row[5], rel=1e-8, abs=0)
    for k, (i, j) in enumerate(_KEYS):
        assert pair.coupling(i, j) == lam[k]
        value = pair.dU_dlambda(j, i)
        assert pair.dU_dlambda(i, j) == value
        for ref in row[33 + k :: 3]:
            if n > 1 and lam[k] == 0:
                # d(lambda^n)/d lambda vanishes exactly. Only subtraction
                # roundoff in the one-sided energy stencil remains.
                assert abs(ref) < 1e-10
                assert value == 0
            else:
                assert value == pytest.approx(ref, rel=1e-8, abs=0)


def test_additive_bond_energy():
    frame = _frame([(2, 2, 2), (3.5, 2, 2)], [0, 0], [9.0] * 3, [(0, 1)])
    pair = atv.potentials.pair.LJCutSoft({(0, 0): [1, 1, 1]}, 2.5)
    sim = atv.Evaluate(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
    sim.set_evaluator(pair)
    sim.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.0]))
    sim.run(frame)
    # Hard LJ and K(r-r0)^2 in reduced units.
    lj = 4 * ((1 / 1.5) ** 12 - (1 / 1.5) ** 6)
    assert frame.meta["energy_pair"] == pytest.approx(lj, rel=1e-8, abs=0)
    assert frame.meta["energy"] == pytest.approx(lj + 0.5, rel=1e-8, abs=0)
    assert pair.dU_dlambda(0, 0) == pytest.approx(lj, rel=1e-8, abs=0)


@pytest.mark.parametrize(
    "row",
    [
        [1, 1],
        [-1, 1, 1],
        [1, 0, 1],
        [1, 1, -0.1],
        [1, 1, 1.01],
        [1, 1, 0, 0],
        [1, 1, 1, 2, 3],
        [np.inf, 1, 1],
        [1, np.nan, 1],
        [1, 1, np.nan],
        [1, 1, 0, np.inf],
    ],
)
def test_bad_row(row):
    with pytest.raises(ValueError, match="lj/cut/soft"):
        atv.potentials.pair.LJCutSoft({(0, 0): row}, 2.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0},
        {"alpha": np.inf},
        {"n": 0.5},
        {"n": np.nan},
        {"special": (0, -1, 1)},
        {"special": (np.nan, 1, 1)},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError, match="lj/cut/soft"):
        atv.potentials.pair.LJCutSoft({(0, 0): [1, 1, 1]}, 2.5, **kwargs)


@pytest.mark.parametrize("cutoff", [None, 1.0])
def test_requires_covering_list(cutoff):
    pair = _pair(2, True, [0.31, 0.62, 1])
    with pytest.raises(RuntimeError, match="evaluation"):
        pair.dU_dlambda(0, 1)
    with pytest.raises(AttributeError):
        pair.cutoff = 1
    sim = atv.Evaluate(units="lj")
    sim.set_evaluator(pair)
    if cutoff is not None:
        sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        sim.run(_chain())


@pytest.mark.parametrize("epsilon, weight", [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
def test_hard_overlap(epsilon, weight):
    pair = atv.potentials.pair.LJCutSoft({(0, 0): [epsilon, 1, 1]}, 2.5, special=(weight, 1, 1))
    frame = _frame([(2, 2, 2)] * 2, [0, 0], [9.0] * 3, [(0, 1)])
    sim = atv.Evaluate(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(pair)
    if epsilon * weight:
        with pytest.raises(RuntimeError, match="singular"):
            sim.run(frame)
        with pytest.raises(RuntimeError, match="evaluation"):
            pair.dU_dlambda(0, 0)
    else:
        sim.run(frame)
        assert frame.meta["energy"] == pair.dU_dlambda(0, 0) == 0
        for k in "xyz":
            np.testing.assert_array_equal(frame["atoms"]["f" + k], 0)
