"""Ordered cosine-squared impropers through the public Frame interface."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")


@pytest.fixture
def frame():
    # Same periodic tuple as LaunchMatchesShiftedOuterBonds, with rows out of tag order.
    xyz = np.array([(11.5, 1, 2), (0.375, 1.5, 1.625), (0.5, 2, 2.75), (11.875, 2.875, 3.25)])
    result = molpy.Frame()
    result.meta["units_style"] = "lj"
    result.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    rows = np.array([2, 3, 0, 1])
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz[rows].T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(4))
    atoms.insert("tag", (7 + 3 * rows).astype(np.int32))
    result["atoms"] = atoms
    block = molpy.Block()
    for col, row in zip(("atomi", "atomj", "atomk", "atoml"), np.argsort(rows), strict=True):
        block.insert(col, np.array([row], dtype=np.uint32))
    block.insert("type_id", np.array([0], dtype=np.uint32))
    result["impropers"] = block
    return result


def test_evaluate_ordered_outer_bonds(frame):
    term = atv.potentials.improper.CosineSquared(K=[3.25], chi0=[math.radians(27)])
    atv.Evaluate(units="lj").set_evaluator(term).run(frame)
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(0.08903377174001974, rel=1e-8, abs=0)
    atoms = frame["atoms"]
    forces = np.column_stack([np.asarray(atoms[k]) for k in ("fx", "fy", "fz")])
    assert forces.shape == (4, 3)
    assert forces[2, 0] == pytest.approx(-0.23883807540190602, rel=1e-8, abs=0)
    assert np.shape(frame.meta["stress"]) == (6,)


@needs("ATV_BUILD_MD")
def test_md_accepts_improper(frame):
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_evaluator(atv.potentials.improper.CosineSquared([3.25], [math.radians(27)]))
    md.run(frame, 0)
    assert frame.meta["energy_improper"] == pytest.approx(0.08903377174001974, rel=1e-8, abs=0)


def test_mismatched_tables_raise():
    with pytest.raises(ValueError, match="equal length"):
        atv.potentials.improper.CosineSquared([1, 2], [0])


def test_coefficients_are_read_only():
    term = atv.potentials.improper.CosineSquared([2], [0.4])
    assert term.K == [2]
    assert term.chi0 == [0.4]
    with pytest.raises(AttributeError):
        term.K = [1]
    with pytest.raises(AttributeError):
        term.chi0 = [0]
