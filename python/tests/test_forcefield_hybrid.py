"""Mixed torsion ownership and conversion through the force-field compiler."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp


def _torsions(labels):
    ff = molpy.ff.forcefield.ForceField(units="real")
    a = ff.def_style("atom", "full").def_type("a", mass=12)
    ends = (a,) * 4
    ff.def_style("dihedral", "opls").def_type("poly", *ends, k1=2, k2=3, k3=4, k4=5)
    ff.def_style("dihedral", "charmm").def_type("signed", *ends, k=2, periodicity=2, phase=37, w=0, lammps_type_id=19)
    periodic = ff.def_style("dihedral", "periodic")
    periodic.def_type("sum", *ends, k1=1, periodicity1=1, phase1=0, k2=2, periodicity2=2, phase2=180)
    periodic.def_type("zero", *ends, k1=0, periodicity1=1, phase1=0)
    periodic.def_type("unused", *ends, k1=7, periodicity1=2, phase1=0)
    f = molpy.Frame()
    f.box = molpy.Box.cube(20)
    f.meta["units_style"] = "real"
    atoms = molpy.Block()
    for key, values in zip("xyz", [[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], strict=True):
        atoms.insert(key, np.asarray(values))
    atoms.insert("type", np.full(4, "a"))
    f["atoms"] = atoms
    if labels:
        block = molpy.Block()
        for i, key in enumerate("ijkl"):
            block.insert("atom" + key, np.full(len(labels), i, dtype=np.uint64))
        block.insert("type", np.array(labels))
        f["dihedrals"] = block
    return ff, f


def _evaluate(system):
    driver = atv.Evaluate(units=system.units)
    if system.cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(system.cutoff, 0.3))
    for term in system.evaluators:
        driver.set_evaluator(term)
    driver.run(system.frame)
    return system.frame


def test_compile_keeps_independent_rows_and_sums_terms_once():
    ff, f = _torsions(["sum", "poly", "zero", "signed", "sum"])
    system = atv.forcefield.compile(ff, f, units="real")
    assert len(system.evaluators) == 3
    ids = list(system.frame["dihedrals"]["type_id"])
    assert len(ids) == 5 and len(set(ids)) == 4 and ids[3] == 19 and ids[0] == ids[4]
    assert "type_id" not in f["dihedrals"]
    assert ff.get_style("dihedral", "opls").get_type_by_name("poly").params["k2"] == 3
    # Evaluate.RunMixedTorsionsWithRepeatedRows in C++.
    assert _evaluate(system).meta["energy"] == pytest.approx(16.402728979905415, rel=1e-12)


def test_compile_rejects_missing_periodic_amplitude_in_mixed_block():
    ff, f = _torsions(["signed", "sum", "incomplete"])
    a = ff.get_style("atom", "full").get_type_by_name("a")
    ff.get_style("dihedral", "periodic").def_type("incomplete", a, a, a, a, periodicity1=2, phase1=90)
    with pytest.raises(atv.forcefield.ForceFieldError, match=r"k1.*incomplete"):
        atv.forcefield.compile(ff, f, units="real")


@pytest.mark.parametrize("other", ["signed", "sum"])
@pytest.mark.parametrize(
    "params, missing",
    [
        ({"k1": 1, "periodicity1": 2, "periodicity2": 3, "phase2": 60}, "k2"),
        ({"k1": 1, "periodicity1": 2, "phase2": 0}, "k2"),
        ({"k1": 1}, "periodicity1"),
        ({"k1": 1, "periodicity1": 2, "k2": 1}, "periodicity2"),
    ],
)
def test_compile_rejects_partial_periodic_term(other, params, missing):
    # Only "sum" supplies all the columns. A null cell and an absent column
    # must identify the same missing parameter on the same type.
    ff, f = _torsions([other, "partial"])
    a = ff.get_style("atom", "full").get_type_by_name("a")
    ff.get_style("dihedral", "periodic").def_type("partial", a, a, a, a, **params)
    with pytest.raises(atv.forcefield.ForceFieldError, match=rf"{missing}.*partial"):
        atv.forcefield.compile(ff, f, units="real")


def test_compile_zero_amplitude_needs_no_periodicity():
    ff, f = _torsions(["off"])
    a = ff.get_style("atom", "full").get_type_by_name("a")
    ff.get_style("dihedral", "periodic").def_type("off", a, a, a, a, k1=0)
    system = atv.forcefield.compile(ff, f, units="real")
    assert system.frame["dihedrals"].n_rows == 1
    assert _evaluate(system).meta["energy"] == 0


def test_compile_zero_type_is_owned():
    ff, f = _torsions(["zero"])
    system = atv.forcefield.compile(ff, f, units="real")
    assert len(system.evaluators) == 1
    result = _evaluate(system)
    assert result.meta["energy"] == 0
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(result["atoms"][key], 0.0)
    np.testing.assert_array_equal(result.meta["stress"], 0.0)


def test_compile_absent_group():
    ff, f = _torsions([])
    assert not atv.forcefield.compile(ff, f, units="real").evaluators


@pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
def test_compile_mixed_improper_and_unstyled_specials():
    ff, f = _torsions([])
    a = ff.get_style("atom", "full").get_type_by_name("a")
    ff.def_style("improper", "periodic").def_type("p", a, a, a, a, k=1.1, periodicity=2, phase=180)
    ff.def_style("improper", "harmonic").def_type("h", a, a, a, a, k=1, chi0=0)
    ff.def_style("pair", "lj/cut", {"cutoff": 4, "mixing": "arithmetic", "shift": 0}).def_type(
        "a", a, a, epsilon=0.1, sigma=1.0
    )
    ff.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, 0.5])
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(3, dtype=np.uint64))
    bonds.insert("atomj", np.arange(1, 4, dtype=np.uint64))
    bonds.insert("type_id", np.full(3, 7, dtype=np.uint64))
    f["bonds"] = bonds
    block = molpy.Block()
    for i, key in enumerate("ijkl"):
        block.insert("atom" + key, np.full(2, i, dtype=np.uint64))
    block.insert("type", np.array(["p", "h"]))
    f["impropers"] = block
    system = atv.forcefield.compile(ff, f, units="real")
    for key in bonds:
        np.testing.assert_array_equal(system.frame["bonds"][key], bonds[key])
    # Evaluate.RunMixedImpropersWithUnstyledBonds in C++.
    assert _evaluate(system).meta["energy"] == pytest.approx(4.660268041287429, rel=1e-10)


@pytest.mark.parametrize("bad", [-1, 2**31, 1.5])
def test_compile_rejects_invalid_ids(bad):
    ff, f = _torsions(["sum"])
    ff.get_style("dihedral", "periodic").get_type_by_name("sum").set(lammps_type_id=bad)
    with pytest.raises(atv.forcefield.ForceFieldError, match="dihedrals: periodic sum has invalid source ID"):
        atv.forcefield.compile(ff, f, units="real")


def test_compile_rejects_topology_id_overflow():
    ff, f = _torsions(["sum"])
    f["dihedrals"].insert("type_id", np.asarray([2**31], dtype=np.uint64))
    with pytest.raises(atv.forcefield.ForceFieldError, match="dihedrals row 0"):
        atv.forcefield.compile(ff, f, units="real")


def test_compile_rejects_null_label():
    ff, f = _torsions(["signed", "sum"])
    f["dihedrals"].set_validity("type", [True, False])
    with pytest.raises(atv.forcefield.ForceFieldError, match="dihedrals row 1"):
        atv.forcefield.compile(ff, f, units="real")


def test_compile_rejects_nonzero_weight_in_mixed_group():
    ff, f = _torsions(["signed", "sum"])
    ff.get_style("dihedral", "charmm").get_type_by_name("signed").set(w=0.5)
    with pytest.raises(atv.forcefield.ForceFieldError, match="weight"):
        atv.forcefield.compile(ff, f, units="real")


def test_compile_rejects_overlapping_names():
    ff, f = _torsions(["signed"])
    a = ff.get_style("atom", "full").get_type_by_name("a")
    ff.get_style("dihedral", "periodic").def_type("signed", a, a, a, a, k1=1, periodicity1=2, phase1=0)
    with pytest.raises(atv.forcefield.ForceFieldError, match=r"dihedrals row 0.*signed.*charmm.*periodic"):
        atv.forcefield.compile(ff, f, units="real")


def test_compile_rejects_one_label_with_two_ids():
    ff, f = _torsions(["sum", "sum"])
    f["dihedrals"].insert("type_id", np.asarray([1, 2], dtype=np.uint64))
    with pytest.raises(atv.forcefield.ForceFieldError, match=r"dihedrals row 1.*sum.*conflicting"):
        atv.forcefield.compile(ff, f, units="real")
