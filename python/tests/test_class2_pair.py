"""Compile molpy numeric pair data and the matching reciprocal solver."""

from unittest.mock import patch

import molpy
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_CLASS2", "ATV_BUILD_KSPACE")

import atomiverse as atv
from atomiverse import forcefield
from atomiverse.longrange import KSpacePPPM
from atomiverse._binding import _cpp


def _dimer(coefficients, tail):
    frame = molpy.io.read_lammps_data(
        f"""Charged dimer

2 atoms
2 atom types

0 32 xlo xhi
0 32 ylo yhi
0 32 zlo zhi

Masses

1 1
2 1

{coefficients}

Atoms # full

9 1 1 1 1 1 1
7 1 2 -1 4 1 1
""".encode()
    )
    frame.meta["units_style"] = "real"
    ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
        frame,
        units="real",
        cutoff=9.5,
        special_lj=(0, 0, 1),
        special_coul=(0, 0, 1),
        tail=tail,
    )
    return ff, frame


def test_compile_class2_pair():
    ff, frame = _dimer(
        "Pair Coeffs # lj/class2/coul/long\n\n1 0.1 2\n2 0.2 3", tail=True
    )
    with pytest.raises(
        forcefield.ForceFieldError, match="kspace_accuracy and kspace_order"
    ):
        forcefield.compile(ff, frame)
    system = forcefield.compile(
        ff,
        frame,
        units="real",
        kspace_accuracy=1e-4,
        kspace_order=5,
        kspace_alpha=0.27,
        kspace_mesh=(20, 20, 20),
    )
    pair, pppm = system.evaluators
    assert isinstance(pair, atv.potentials.pair.LJClass2CoulLong)
    assert isinstance(pppm, KSpacePPPM)
    assert (pppm.alpha, pppm.order, list(pppm.mesh)) == (0.27, 5, [20, 20, 20])
    assert list(system.frame["atoms"]["tag"]) == [9, 7]


def test_compile_class2_explicit_pairij():
    coefficients = "PairIJ Coeffs # lj/class2/coul/long\n\n1 1 0.1 2\n1 2 0.75 3\n2 2 0.2 3"
    ff, frame = _dimer(coefficients, tail=False)
    with patch.object(_cpp, "PairLJClass2CoulLong", wraps=atv.potentials.pair.LJClass2CoulLong) as constructor:
        forcefield.compile(ff, frame, units="real", kspace_accuracy=1e-4, kspace_order=5)
    constructor.assert_called_once()
    rows = constructor.call_args.args[0]
    assert {(r.type_i, r.type_j): (r.epsilon, r.sigma) for r in rows} == {
        (1, 1): (0.1, 2), (1, 2): (0.75, 3), (2, 2): (0.2, 3)
    }
