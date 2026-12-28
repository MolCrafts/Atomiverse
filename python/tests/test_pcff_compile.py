"""Translate the complete 27589 coefficient inventory without a driver or force calculation.

``tests/data/pcff_27589_cut/system.data`` keeps every coefficient section of system
27589 (100 rows each) and the topology of one TFSI anion and one Li cation.
"""

import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_CLASS2", "ATV_BUILD_KSPACE")

from atomiverse import forcefield
from atomiverse.longrange import KSpacePPPM
from atomiverse._binding import _cpp


def test_pcff_compiles_all_five_styles():
    data = Path(__file__).resolve().parents[2] / "tests/data/pcff_27589_cut/system.data"
    frame = molpy.io.read_lammps_data(data)
    frame.meta["units_style"] = "real"
    ff = molpy.io.lammps.LammpsForcefieldReader().read_data_coeffs(
        frame,
        units="real",
        cutoff=9.5,
        special_lj=(0, 0, 1),
        special_coul=(0, 0, 1),
        tail=True,
    )
    styles = {
        "pair": "PairLJClass2CoulLong",
        "bond": "BondClass2",
        "angle": "AngleClass2",
        "dihedral": "DihedralClass2",
        "improper": "ImproperClass2",
    }
    classes = {kind: getattr(_cpp, name) for kind, name in styles.items()}
    # Observe the actual constructor arguments, including rows unused in the
    # topology. Every call still constructs the production native component.
    with ExitStack() as stack:
        calls = {
            kind: stack.enter_context(patch.object(_cpp, name, wraps=classes[kind])) for kind, name in styles.items()
        }
        system = forcefield.compile(
            ff,
            frame,
            units="real",
            kspace_accuracy=1e-4,
            kspace_order=5,
            kspace_mesh=(20, 20, 20),
            kspace_alpha=0.27389933,
        )
    assert len(system.evaluators) == 6
    assert {type(t) for t in system.evaluators} == {*classes.values(), KSpacePPPM}
    pair, pppm = system.evaluators[:2]
    assert isinstance(pair, classes["pair"])
    assert (pppm.alpha, pppm.order, tuple(pppm.mesh)) == (0.27389933, 5, (20, 20, 20))
    for kind, call in calls.items():
        call.assert_called_once()
        rows = call.call_args.args[0]
        assert len(rows) == 100
        if kind == "pair":
            assert sorted((r.type_i, r.type_j) for r in rows) == [(i, i) for i in range(1, 101)]
            assert call.call_args.args[1:] == (0.27389933, 9.5, (0, 0, 1), (0, 0, 1), True)
        else:
            assert sorted(r.type_id for r in rows) == list(range(1, 101))
            block = kind + "s"
            np.testing.assert_array_equal(system.frame[block]["type_id"], frame[block]["type_id"])
    source = {int(row.params["lammps_type_id"]): row.params for row in ff.get_style("improper", "class2").get_types()}
    for row in calls["improper"].call_args.args[0]:
        params = source[row.type_id]
        for field in ("k", "aa_k1", "aa_k2", "aa_k3"):
            assert getattr(row, field) == params[field]
        for field in ("chi0", "aa_theta1", "aa_theta2", "aa_theta3"):
            assert getattr(row, field) == pytest.approx(math.radians(params[field]), abs=1e-15, rel=0)
