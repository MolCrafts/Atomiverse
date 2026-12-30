"""Numeric class2 bond, angle and dihedral rows through the public compiler."""

import math
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_CLASS2")

import atomiverse as atv
from atomiverse import forcefield


def _system(*, harmonic_angle=False):
    frame = molpy.io.read_lammps_data(b"""Asymmetric triad

3 atoms
1 atom types
2 bonds
17 bond types
1 angles
23 angle types

0 15 xlo xhi
0 15 ylo yhi
0 15 zlo zhi

Masses

1 12

Atoms # full

91 1 1 0 2.2 1 1
17 1 1 0 1 1 1
48 1 1 0 1 2.5 1

Bonds

1 17 91 17
2 3 17 48

Angles

1 23 91 17 48
""")
    frame.meta["units_style"] = "real"
    ff = molpy.ff.forcefield.ForceField("triad", units="real")
    atom = ff.def_style("atom", "full").def_type("1", mass=12.0)
    bond = ff.def_style("bond", "class2")
    bond.def_type("long", atom, atom, lammps_type_id=17, r0=1.0, k2=1.0, k3=-2.0, k4=3.0)
    bond.def_type("short", atom, atom, lammps_type_id=3, r0=1.6, k2=4.0, k3=5.0, k4=6.0)
    if harmonic_angle:
        ff.def_style("angle", "harmonic").def_type("bend", atom, atom, atom, k=2, theta0=70)
        frame["angles"].insert("type", np.array(["bend"]))
        return ff, frame
    angle = ff.def_style("angle", "class2")
    angle.def_type(
        "bend",
        atom,
        atom,
        atom,
        lammps_type_id=23,
        theta0=70.0,
        k2=2.0,
        k3=-1.0,
        k4=3.0,
        bb_m=-4.0,
        bb_r1=1.3,
        bb_r2=0.9,
        ba_n1=1.4,
        ba_n2=-2.3,
        ba_r1=1.1,
        ba_r2=1.7,
    )
    return ff, frame


@pytest.mark.parametrize("units", ["real", "metal"])
def test_compile_class2_bond_angle_source_ids(units):
    ff, frame = _system()
    result = forcefield.compile(ff, frame, units=units)
    assert {type(term) for term in result.evaluators} == {atv.potentials.bond.Class2, atv.potentials.angle.Class2}
    assert list(result.frame["bonds"]["type_id"]) == [17, 3]
    assert list(result.frame["angles"]["type_id"]) == [23]
    bonds = next(t for t in result.evaluators if isinstance(t, atv.potentials.bond.Class2))
    assert [row.type_id for row in bonds.rows] == [3, 17]
    factor = 1.0 if units == "real" else 1.0 / 23.060547830619
    for row, expected in zip(bonds.rows, [(1.6, 4, 5, 6), (1.0, 1, -2, 3)], strict=True):
        assert row.r0 == expected[0]
        np.testing.assert_allclose([row.k2, row.k3, row.k4], np.array(expected[1:]) * factor, rtol=1e-8)
    (angle,) = next(t for t in result.evaluators if isinstance(t, atv.potentials.angle.Class2)).rows
    assert angle.theta0 == pytest.approx(math.radians(70))
    assert (angle.bb_r1, angle.bb_r2, angle.ba_r1, angle.ba_r2) == (1.3, 0.9, 1.1, 1.7)
    np.testing.assert_allclose(
        [angle.k2, angle.k3, angle.k4, angle.bb_m, angle.ba_n1, angle.ba_n2],
        np.array([2, -1, 3, -4, 1.4, -2.3]) * factor,
        rtol=1e-8,
    )


def test_compile_class2_missing_bond_type():
    ff, frame = _system()
    ff.get_style("bond", "class2").del_type("long")
    with pytest.raises(forcefield.ForceFieldError, match=r"bonds: missing class2 coefficients.*17"):
        forcefield.compile(ff, frame, units="real")


def test_compile_class2_bond_with_labelled_angle_and_mass_table():
    ff, frame = _system(harmonic_angle=True)
    del frame["atoms"]["mass"]
    result = forcefield.compile(ff, frame, units="real")
    assert list(result.frame["atoms"]["mass"]) == [12, 12, 12]
    assert list(result.frame["bonds"]["type_id"]) == [17, 3]
    assert list(result.frame["angles"]["type_id"]) == [0]
    assert "mass" not in frame["atoms"]


@pytest.mark.parametrize("units", ["real", "metal"])
def test_compile_class2_dihedral_source_id_and_angles(units):
    frame = molpy.io.read_lammps_data(b"""Signed four-atom torsion

4 atoms
1 atom types
1 dihedrals
18 dihedral types

0 15 xlo xhi
0 15 ylo yhi
0 15 zlo zhi

Masses

1 12

Atoms # full

9 1 1 0 2 3 2
3 1 1 0 2 2 2
71 1 1 0 3 2 2
12 1 1 0 3 3 3

Dihedrals

1 18 9 3 71 12
""")
    frame.meta["units_style"] = "real"
    ff = molpy.ff.forcefield.ForceField("torsion", units="real")
    atom = ff.def_style("atom", "full").def_type("1", mass=12.0)
    torsions = ff.def_style("dihedral", "class2")
    # fmt: off
    params = {
        "k1": 1.5, "phi1": -30, "k2": -2.3, "phi2": 21, "k3": 0.3, "phi3": -44,
        "mbt_a1": 0, "mbt_a2": 0, "mbt_a3": 0, "mbt_r2": 0.9,
        "ebt_b1": 0, "ebt_b2": 0, "ebt_b3": 0, "ebt_c1": 0, "ebt_c2": 0, "ebt_c3": 0,
        "ebt_r1": 1.3, "ebt_r3": 1.65,
        "at_d1": 3.1, "at_d2": 0, "at_d3": 0, "at_e1": -2.3, "at_e2": 0, "at_e3": 0,
        "at_theta1": 87, "at_theta2": 103, "aat_m": 0.75, "aat_theta1": 75, "aat_theta2": 122,
        "bb13_n": 1.8, "bb13_r1": 1.12, "bb13_r3": 1.56,
    }
    # fmt: on
    torsions.def_type("used", atom, atom, atom, atom, lammps_type_id=18, **params)
    torsions.def_type("unused", atom, atom, atom, atom, lammps_type_id=3, **(params | {"k1": 100}))
    result = forcefield.compile(ff, frame, units=units)
    (term,) = result.evaluators
    assert isinstance(term, atv.potentials.dihedral.Class2)
    assert list(result.frame["dihedrals"]["type_id"]) == [18]
    assert [row.type_id for row in term.rows] == [3, 18]
    row = term.rows[1]
    factor = 1.0 if units == "real" else 1.0 / 23.060547830619
    np.testing.assert_allclose(row.k, np.array([1.5, -2.3, 0.3]) * factor, rtol=1e-8)
    np.testing.assert_allclose(row.phase, np.radians([-30, 21, -44]), atol=1e-15, rtol=0)
    np.testing.assert_allclose(
        [row.at_d[0], row.at_e[0], row.aat_m, row.bb13_n], np.array([3.1, -2.3, 0.75, 1.8]) * factor, rtol=1e-8
    )
    np.testing.assert_allclose(
        [row.at_theta1, row.at_theta2, row.aat_theta1, row.aat_theta2],
        np.radians([87, 103, 75, 122]),
        atol=1e-15,
        rtol=0,
    )
    assert (row.bb13_r1, row.bb13_r3) == (1.12, 1.56)


def _hybrid(reflect=False):
    ff = molpy.ff.forcefield.ForceField(units="real")
    a = ff.def_style("atom", "full").def_type("A", mass=12.0)
    ff.def_style("bond", "harmonic").def_type("one", a, a, k=42.0, r0=1.19, lammps_type_id=17)
    ff.def_style("bond", "class2").def_type("two", a, a, r0=1.34, k2=32.0, k3=-2.0, k4=1.5, lammps_type_id=900000001)
    ff.def_style("angle", "harmonic").def_type("one", a, a, a, k=8.0, theta0=106.0, lammps_type_id=17)
    ff.def_style("angle", "class2").def_type(
        "two",
        a,
        a,
        a,
        theta0=111.0,
        k2=11.0,
        k3=-1.0,
        k4=0.7,
        bb_m=1.2,
        bb_r1=1.21,
        bb_r2=1.38,
        ba_n1=0.8,
        ba_n2=-0.35,
        ba_r1=1.24,
        ba_r2=1.32,
        lammps_type_id=900000001,
    )
    ff.def_style("dihedral", "multi/harmonic").def_type(
        "one", a, a, a, a, a1=0.3, a2=-0.8, a3=0.25, a4=0.5, a5=-0.11, lammps_type_id=17
    )
    ff.def_style("dihedral", "charmm").def_type(
        "two", a, a, a, a, k=0.72, periodicity=3, phase=37.0, w=0.0, lammps_type_id=900000001
    )
    ff.def_style("improper", "harmonic").def_type("one", a, a, a, a, k=0.83, chi0=0.0, lammps_type_id=17)
    ff.def_style("improper", "cvff").def_type(
        "two", a, a, a, a, k=0.41, sign=-1, periodicity=2, lammps_type_id=900000001
    )
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.ortho([16.0, 17.0, 18.0])
    xyz = np.asarray(
        [
            (15.43, 3.21, 4.37),
            (0.65, 3.51, 4.17),
            (1.32, 4.62, 4.58),
            (2.43, 4.25, 5.36),
            (3.37, 5.29, 5.09),
            (4.24, 5.07, 3.94),
            (5.28, 6.04, 4.27),
            (10.0, 12.0, 13.0),
        ]
    )
    if reflect:
        xyz[:, 2] = 18.0 - xyz[:, 2]
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type", np.full(8, "A"))
    atoms.insert("tag", np.arange(1, 9, dtype=np.int32))
    frame["atoms"] = atoms
    for name, width in (("bonds", 2), ("angles", 3), ("dihedrals", 4), ("impropers", 4)):
        b = molpy.Block()
        starts = np.arange(8 - width, dtype=np.uint64)
        for j, end in enumerate("kjil" if name == "impropers" else "ijkl"[:width]):
            b.insert("atom" + end, starts + j)
        b.insert("type_id", np.where(starts % 2, 900000001, 17).astype(np.uint64))
        frame[name] = b
    return ff, frame


# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), real, periodic, pair_style zero 6,
# run 0 on _hybrid with type 17 -> 1 and 900000001 -> 2. Each hybrid style
# and its coefficients occur in definition order. thermo_modify norm no.
# pe ebond eangle edihed eimp, compute bond/angle/dihedral/improper [1],[2],
# gather_atoms f in tag order, then P * volume / nktv2p (xx yy zz xy xz yz).
@pytest.mark.parametrize("reflect", [False, True])
def test_compile_hybrid_bonded_pin(reflect):
    pin = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/hybrid_bonded.npy")[int(reflect)]
    ff, frame = _hybrid(reflect)
    system = forcefield.compile(ff, frame, units="real")
    assert len(system.evaluators) == 8
    assert "mass" not in frame["atoms"]
    for block in ("bonds", "angles", "dihedrals", "impropers"):
        for end in frame[block]:
            np.testing.assert_array_equal(system.frame[block][end], frame[block][end])
    driver = atv.Evaluate(units="real")
    for term in system.evaluators:
        driver.set_evaluator(term)
    f = system.frame
    for _ in range(2):
        driver.run(f)
        forces = np.column_stack([f["atoms"]["f" + k] for k in "xyz"])[np.argsort(f["atoms"]["tag"])]
        energy = [
            f.meta[key] for key in ("energy", "energy_bond", "energy_angle", "energy_dihedral", "energy_improper")
        ]
        np.testing.assert_allclose(energy, pin[:5], rtol=1e-8, atol=0.0)
        np.testing.assert_allclose(forces.ravel(), pin[13:37], rtol=1e-8, atol=0.0)
        np.testing.assert_array_equal(forces[-1], 0.0)
        np.testing.assert_allclose(f.meta["stress"], pin[37:], rtol=1e-8, atol=0.0)
    for i, expected in enumerate(pin[5:13]):
        fresh = forcefield.compile(ff, frame, units="real")
        single = atv.Evaluate(units="real")
        single.set_evaluator(fresh.evaluators[i])
        single.run(fresh.frame)
        np.testing.assert_allclose(fresh.frame.meta["energy"], expected, rtol=1e-8, atol=0.0)


@pytest.mark.parametrize("category", ["bond", "angle", "dihedral", "improper"])
@pytest.mark.parametrize("problem", ["missing", "overlap", "contradiction"])
def test_compile_hybrid_requires_one_owner(category, problem):
    ff, frame = _hybrid()
    block = frame[category + "s"]
    first, second = ff.get_styles(category)
    if problem == "missing":
        ids = np.asarray(block["type_id"]).copy()
        ids[0] = 222
        block.insert("type_id", ids)
    elif problem == "overlap":
        second.get_type_by_name("two").set(lammps_type_id=17)
    else:
        block.insert("type", np.where(np.arange(block.n_rows) % 2, "one", "two"))
    with pytest.raises(forcefield.ForceFieldError, match=category + "s row [01]") as exc:
        forcefield.compile(ff, frame, units="real")
    if problem != "missing":
        assert first.name in str(exc.value) and second.name in str(exc.value)
