"""Numeric class2 bond and angle rows through the public compiler and CPU MD."""

import math

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_CLASS2", "ATV_BUILD_MD")

from atomiverse import (
    AngleClass2,
    BondClass2,
    MD,
    NeighborList,
    VelocityVerlet,
    forcefield,
)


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
    bond.def_type(
        "long", atom, atom, lammps_type_id=17, r0=1.0, k2=1.0, k3=-2.0, k4=3.0
    )
    bond.def_type("short", atom, atom, lammps_type_id=3, r0=1.6, k2=4.0, k3=5.0, k4=6.0)
    if harmonic_angle:
        ff.def_style("angle", "harmonic").def_type(
            "bend", atom, atom, atom, k=2, theta0=70
        )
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
    assert {type(term) for term in result.evaluators} == {BondClass2, AngleClass2}
    assert list(result.frame["bonds"]["type_id"]) == [17, 3]
    assert list(result.frame["angles"]["type_id"]) == [23]
    md = MD(units=units)
    md.set_integrator(VelocityVerlet(1.0))
    md.set_neighbor(NeighborList(3.0, 0.5))
    for evaluator in result.evaluators:
        md.set_evaluator(evaluator)
    md.run(result.frame, 0)
    d = math.radians(20)
    bond = 0.2**2 - 2 * 0.2**3 + 3 * 0.2**4 + 4 * 0.1**2 - 5 * 0.1**3 + 6 * 0.1**4
    angle = (
        2 * d**2 - d**3 + 3 * d**4 - 4 * (-0.1) * 0.6 + d * (1.4 * 0.1 - 2.3 * (-0.2))
    )
    factor = 1.0 if units == "real" else 1.0 / 23.060547830619
    assert result.frame.meta["energy_bond"] == pytest.approx(factor * bond, rel=1e-8)
    assert result.frame.meta["energy_angle"] == pytest.approx(factor * angle, rel=1e-8)
    assert result.frame.meta["energy"] == pytest.approx(
        factor * (bond + angle), rel=1e-8
    )


def test_compile_class2_missing_bond_type():
    ff, frame = _system()
    ff.get_style("bond", "class2").del_type("long")
    with pytest.raises(
        forcefield.ForceFieldError, match=r"bonds: missing class2 coefficients.*17"
    ):
        forcefield.compile(ff, frame, units="real")


def test_compile_class2_bond_with_labelled_angle_and_mass_table():
    ff, frame = _system(harmonic_angle=True)
    del frame["atoms"]["mass"]
    result = forcefield.compile(ff, frame, units="real")
    assert list(result.frame["atoms"]["mass"]) == [12, 12, 12]
    assert list(result.frame["bonds"]["type_id"]) == [17, 3]
    assert list(result.frame["angles"]["type_id"]) == [0]
    assert "mass" not in frame["atoms"]
