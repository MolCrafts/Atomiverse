"""Slater electrostatics on charged periodic Frames."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")


def test_slater_read_only_parameters():
    default = atv.potentials.pair.CoulSlaterCut(1.2, 9)
    assert default.special_bonds == (1, 1, 1)
    assert default.coulomb is None
    pair = atv.potentials.pair.CoulSlaterCut(1.2, 9, s12=0, s13=0.25, s14=0.5, coulomb=2)
    assert pair.special_bonds == (0, 0.25, 0.5)
    assert pair.coulomb == 2
    with pytest.raises(AttributeError):
        pair.special_bonds = (1, 1, 1)
    with pytest.raises(AttributeError):
        pair.coulomb = 1


def _frame(xyz, charged=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.ortho([24, 25, 26])
    atoms = molpy.Block()
    n = len(xyz)
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.arange(n, dtype=np.uint64) % 2)
    for axis, values in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, values.copy())
    if charged:
        atoms.insert("charge", np.resize([0.8, -0.65], n))
    frame["atoms"] = atoms
    return frame


# LAMMPS 22 Jul 2025 Update 4, units real, periodic cell and charges above.
# pair_style coul/slater/cut 1.2 9, pair_coeff * *, dielectric 2.75,
# zero velocities, run 0. pe = epair = ecoul, gather f by id and convert
# pxx ... pyz to the virial by multiplying by volume / 68568.415.
def test_slater_periodic_outputs():
    frame = _frame([[0.12, 4.1, 6.2], [23.96, 4.23, 6.13]])
    force = np.array([-5.919841777793978, 4.809871444457631, -2.5899307777848732])
    virial = [
        -0.9471746844470488,
        -0.6252832877794959,
        -0.18129515444494082,
        0.7695794311132148,
        -0.41438892444557496,
        0.3366910011120349,
    ]
    sim = atv.Evaluate(units="real")
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(decay_length=1.2, cutoff=9, coulomb=332.06371 / 2.75))
    sim.run(frame)
    for key in ("energy", "energy_pair"):
        np.testing.assert_allclose(frame.meta[key], -51.36430778452682, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    rows = np.argsort(atoms["tag"])
    actual = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(actual[rows], [force, -force], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


@pytest.mark.parametrize("cutoff", [None, 8.9])
def test_slater_requires_covering_list(cutoff):
    sim = atv.Evaluate(units="real")
    if cutoff is not None:
        sim.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(1.2, 9))
    with pytest.raises(RuntimeError, match=r"(?i)neighbor|cutoff"):
        sim.run(_frame([(1, 2, 3), (2, 2, 3)]))


def test_slater_requires_charge():
    sim = atv.Evaluate(units="real")
    sim.set_neighbor(atv.neighbor.NeighborList(9, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(1.2, 9))
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(_frame([(1, 2, 3), (2, 2, 3)], charged=False))


def test_slater_scales_full_bonded_interaction(bonded_frame):
    weight = 0.25
    # Unit bond and lambda=2 give t=1. No other site carries charge.
    bonded_frame["atoms"].insert("charge", np.array([1.0, -1.0, 0.0, 0.0]))
    sim = atv.Evaluate(units="lj").set_neighbor(atv.neighbor.NeighborList(4, 0.5))
    sim.set_evaluator(atv.potentials.pair.CoulSlaterCut(2, 4, s12=weight)).run(bonded_frame)
    assert bonded_frame.meta["energy"] == pytest.approx(-weight * (1 - 1.5 / np.e), rel=1e-12, abs=0)
    assert bonded_frame["atoms"]["fx"][0] == pytest.approx(weight * (1 - 2.5 / np.e), rel=1e-12, abs=0)
