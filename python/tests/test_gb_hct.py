"""Hawkins–Cramer–Truhlar solvent through Evaluate."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

GbHct = atv.potentials.GbHct
_MODES = [GbHct.Mode.NoCutoff, GbHct.Mode.CutoffNonPeriodic, GbHct.Mode.CutoffPeriodic]

if hasattr(_cpp._Evaluate, "set_neighbor"):
    # OpenMM 8.6.1.dev-b399af4 Reference GBSAHCTForce, kappa=0, dielectrics 1/78.3.
    # Replace 138.935485 in both polar terms with 138.93545764498222 kJ nm/mol/e².
    # Axes: mode, polar/ACE/total, distance (Å), getState energy (kcal/mol)
    # followed by each atom's xyz forces (kcal/mol/Å). Inputs below use real units.
    _PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/gb_hct.npy")
    _DISTANCES = [0.9999, 1.0001, 2.8199, 2.8201, 4.13, 9.9999, 10.0, 10.0001]

    @pytest.mark.parametrize("mode", range(3))
    @pytest.mark.parametrize("part", ["polar", "ace", "total"])
    def test_run_matches_directed_screening_and_cutoff_pins(mode, part):
        options = {"gamma": 0.0} if part == "polar" else {}
        gb = GbHct([1.0, 2.0, 1.637], [1.0, 1.0, 0.73], _MODES[mode], 10.0 if mode else 0.0, **options)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(12.0, 0.5)).set_evaluator(gb)
        for index, r in enumerate(_DISTANCES):
            a = np.array([38.75 if mode == 2 else 10.0, 10.0, 10.0])
            v = np.array([1.0, 0.0, 0.0]) if r == 10 else np.array([2.0, 1.0, 2.0]) / 3
            xyz = np.array([a, a + r * v, a + np.array([1.17, -1.56, 0.76])]) % 40
            frame = molpy.Frame()
            frame.meta["units_style"] = "real"
            frame.box = molpy.Box.cube(40)
            atoms = molpy.Block()
            atoms.insert("tag", np.array([42, 7, 11], dtype=np.int32))
            atoms.insert("type_id", np.arange(3, dtype=np.uint64))
            atoms.insert("charge", np.zeros(3) if part == "ace" else np.array([0.37, -0.52, 0.0]))
            for axis, values in zip("xyz", xyz.T, strict=True):
                atoms.insert(axis, values.copy())
            frame["atoms"] = atoms
            driver.run(frame)
            force = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
            expected = _PINS[mode, ["polar", "ace", "total"].index(part), index]
            np.testing.assert_allclose(
                np.r_[frame.meta["energy"], force.ravel()], expected, rtol=1e-8, atol=0, err_msg=f"{r=}"
            )
            assert sorted(gb.radius_tags) == [7, 11, 42]
            assert gb.polar_energy == pytest.approx(0.0 if part == "ace" else _PINS[mode, 0, index, 0], rel=1e-8, abs=0)
            assert gb.ace_energy == pytest.approx(0.0 if part == "polar" else _PINS[mode, 1, index, 0], rel=1e-8, abs=0)
