"""Signed proper torsions via the two local drivers."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv
import molpy


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_signed_torsion(driver):
    xyz = [[3, 4, 4], [4, 4, 4], [4, 5, 4], [4, 5, 5]]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([10.0, 11.0, 12.0])
    atoms = molpy.Block()
    for axis, col in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, col.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    tuples = molpy.Block()
    types = np.zeros(1, dtype=np.uint32)
    for offset, name in enumerate(("atomi", "atomj", "atomk", "atoml")):
        tuples.insert(name, types + offset)
    tuples.insert("type_id", types)
    frame["dihedrals"] = tuples
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.dihedral.Quadratic(K=[1.5], phi0=[-np.pi / 2]))
    gc.collect()
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        sim.set_thermo(1, keywords=["pe", "press"])
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    assert forces.shape == (4, 3)
    assert np.shape(frame.meta["stress"]) == (6,)
    assert frame.meta["energy"] == frame.meta["energy_dihedral"]
    assert frame.meta["energy_dihedral"] == pytest.approx(14.804406601634037, rel=1e-8)
    assert forces[0, 2] == pytest.approx(9.42477796076938, rel=1e-8)


@pytest.mark.parametrize("name", ["K", "phi0"])
def test_coefficients_are_read_only_snapshots(name):
    tables = {"K": [1.5, 0.0, 2.0], "phi0": [-0.25, 4.0, 1.5]}
    term = atv.potentials.dihedral.Quadratic(**tables)
    values = getattr(term, name)
    assert values == tables[name]
    values[1] = 42.0
    assert getattr(term, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(term, name, values)


def test_constructor_rejects_mismatched_coefficients():
    with pytest.raises(ValueError, match="DihedralQuadratic"):
        atv.potentials.dihedral.Quadratic([1.0], [])
