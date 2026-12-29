"""Second-generation hydrocarbon bonds through Evaluate and MD."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
BOX = [20.0, 21.0, 22.0]


def _pins():
    # LAMMPS 22 Jul 2025 update 4, metal, periodic BOX, newton on, pair_style rebo,
    # pair_coeff * * CH.rebo C H, neighbor 0.3 bin, run 0. Each record contains
    # N, pe, c_bo[1] (compute pair rebo), compute pressure NULL pair * vol/1.6021765e6,
    # then N rows of Z, xyz and gathered forces in creation order.
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/rebo.npy"
    data = np.load(path)
    pos = 1
    for _ in range(int(data[0])):
        n = int(data[pos])
        end = pos + 9 + 7 * n
        yield data[pos + 1 : pos + 9], data[pos + 9 : end].reshape(n, 7)
        pos = end
    assert pos == len(data)


def _frame(rows, style="metal", shift=0, species=True):
    frame = molpy.Frame()
    frame.box = molpy.Box.ortho(BOX)
    frame.meta["units_style"] = style
    atoms = molpy.Block()
    for key, col in zip("xyz", ((rows[:, 1:4] + shift) % BOX).T, strict=True):
        atoms.insert(key, col.copy())
        atoms.insert("v" + key, np.zeros(len(rows)))
    atoms.insert("tag", np.arange(1, len(rows) + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(len(rows), dtype=np.uint64))
    if species:
        atoms.insert("atomic_number", rows[:, 0].astype(np.uint64))
    atoms.insert("mass", np.where(rows[:, 0] == 6, 12.011, 1.008))
    frame["atoms"] = atoms
    return frame


@needs_neighbor
@pytest.mark.parametrize("driver", ["evaluate", pytest.param("md", marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize("values, rows", list(_pins()))
def test_run_matches_rebo(values, rows, driver):
    frame = _frame(rows)
    term = atv.potentials.REBO()
    assert term.device == "cpu"
    assert term.neighbor_cutoff == 2
    neighbors = atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3)
    if driver == "evaluate":
        atv.Evaluate(units="metal").set_neighbor(neighbors).set_evaluator(term).run(frame)
    else:
        md = atv.md.MD(device="cpu", units="metal")
        md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        md.set_neighbor(neighbors)
        md.set_evaluator(term)
        md.run(frame, 0)
    _check(frame, values, rows)


def _check(frame, values, rows):
    actual = [frame.meta["energy"], frame.meta["energy_pair"], *frame.meta["stress"]]
    np.testing.assert_allclose(actual, values, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(forces[np.argsort(atoms["tag"])], rows[:, 4:], rtol=1e-8, atol=0)


@needs_neighbor
def test_run_across_faces_in_reverse_order():
    values, rows = next(_pins())
    frame = _frame(rows[::-1], shift=[6.2, 11.1, 12.0])
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    driver.set_evaluator(atv.potentials.REBO()).run(frame)
    _check(frame, values, rows[::-1])


@pytest.mark.parametrize("cutoff", [None, pytest.param(1.99, marks=needs_neighbor)])
def test_run_requires_neighbor_coverage(cutoff):
    _, rows = next(_pins())
    driver = atv.Evaluate(units="metal")
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    driver.set_evaluator(atv.potentials.REBO())
    with pytest.raises(RuntimeError, match=r"neighbor|Neighbor"):
        driver.run(_frame(rows))


@needs_neighbor
@pytest.mark.parametrize("fault", ["units", "absent", "oxygen", "coincident"])
def test_run_rejects_invalid_inputs(fault):
    _, rows = next(_pins())
    style = "real" if fault == "units" else "metal"
    if fault == "oxygen":
        rows[0, 0] = 8
    if fault == "coincident":
        rows[0, 1:4] = rows[1, 1:4]
    driver = atv.Evaluate(units=style).set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    driver.set_evaluator(atv.potentials.REBO())
    frame = _frame(rows, style=style, species=fault != "absent")
    with pytest.raises((ValueError, RuntimeError), match=r"atomic_number|metal|distinct"):
        driver.run(frame)
