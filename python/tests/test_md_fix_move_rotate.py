"""Prescribed rotation with periodic crossings and one mobile atom."""

from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic atomic
# cell and atoms below, pair_style lj/cut 2.5, pair_coeff * * 1 1, shift yes,
# neighbor 0.01 bin, delay 0 every 1 check yes, dt .008. Type 2 nve, type 1
# move rotate .02 5 5 1 2 2 .64 units box, with and without setforce 0 0 0.
# Run 0,1,3,6 then separately 10. Columns: step, total pe (norm no),
# gather_atoms x, v, image, f (bare), f (projected), triples in tag order.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/fix_move_rotate.npy")


def _columns(frame, prefix):
    atoms = frame["atoms"]
    return np.column_stack([atoms[prefix + k] for k in "xyz"])[np.argsort(atoms["tag"])].ravel()


@pytest.mark.parametrize("rows", [_PINS[:4], _PINS[4:]], ids=["split", "continuous"])
def test_run_matches_rotor_and_mobile_by_tag(rows):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("type_id", np.array([1, 1, 1, 2], dtype=np.uint64))
    atoms.insert("mass", np.ones(4))
    xyz = np.array([[9.93, 5, 6.2], [0.2, 6.3, 5], [0.02, 5, 5], [8.6, 4.6, 5.3]])
    for k, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(k, column.copy())
        atoms.insert("v" + k, np.zeros(4))
        atoms.insert("i" + k, np.array([-int(k == "x"), 0, 0, 0], dtype=np.int32))
    frame["atoms"] = atoms

    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.008))
    md.set_observer(atv.md.FixMove(point=(0.02, 5, 5), axis=(1, 2, 2), period=0.64, type_id=1, dt=0.1))
    bare = atv.Evaluate(units="lj")
    for driver in (md, bare):
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.01))
        driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))

    step = 0
    for pin in rows:
        md.run(frame, int(pin[0]) - step)
        step = int(pin[0])
        np.testing.assert_array_equal(_columns(frame, "i"), pin[26:38])
        for prefix, ref in (("", pin[2:14]), ("v", pin[14:26])):
            tolerance = np.where(ref == 0, 1e-10, 1e-8 * np.maximum(1, np.abs(ref)))
            np.testing.assert_array_less(np.abs(_columns(frame, prefix) - ref), tolerance)
        snapshot = frame.copy()
        bare.run(snapshot)
        for state, forces in ((frame, pin[50:]), (snapshot, pin[38:50])):
            assert state.meta["energy"] == pytest.approx(pin[1], rel=1e-8, abs=0)
            tolerance = np.where(forces == 0, 1e-10, 1e-8 * np.abs(forces))
            np.testing.assert_array_less(np.abs(_columns(state, "f") - forces), tolerance)


def test_constructor_exposes_only_the_selected_motion():
    linear = atv.md.FixMove(1, 2, 3, 7, 0.1)
    assert (linear.vx, linear.vy, linear.vz) == (1, 2, 3)
    with pytest.raises(RuntimeError, match="translation"):
        _ = linear.period
    rotation = atv.md.FixMove((4, 5, 6), (1, 2, 2), 2, 7, 0.1)
    assert tuple(rotation.point) == (4, 5, 6)
    assert tuple(rotation.axis) == pytest.approx((1 / 3, 2 / 3, 2 / 3))
    assert (rotation.period, rotation.type_id, rotation.timestep) == (2, 7, 0.1)
    with pytest.raises(RuntimeError, match="rotation"):
        _ = rotation.vx
    with pytest.raises(AttributeError):
        rotation.period = 1


def test_set_observer_borrows_exclusively():
    move = atv.md.FixMove((0, 0, 0), (0, 0, 1), 4, 1, 0.1)
    md = atv.md.MD(units="lj").set_observer(move)
    other = atv.md.MD(units="lj")
    with pytest.raises(ValueError, match="already attached"):
        other.set_observer(move)
    with pytest.raises(ValueError, match="already attached"):
        md.set_observer(move)
    del md
    other.set_observer(move)
