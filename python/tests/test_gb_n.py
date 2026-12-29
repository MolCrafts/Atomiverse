"""Original GB-neck solvent through the public Evaluate driver."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from gb_obc_helpers import _frame

GbN = atv.potentials.GbN
_MODES = [GbN.Mode.NoCutoff, GbN.Mode.CutoffNonPeriodic, GbN.Mode.CutoffPeriodic]


@pytest.mark.parametrize("options", [{"kappa": 0.1}, {"SA": "LCPO"}])
def test_constructor_rejects_unsupported_models(options):
    with pytest.raises(TypeError):
        GbN([1.5], [0.8], **options)


@pytest.mark.parametrize("mode", _MODES)
def test_run_requires_registered_list(mode):
    gb = GbN([1.5], [0.8], mode, 0 if mode == GbN.Mode.NoCutoff else 5)
    with pytest.raises(RuntimeError, match="neighbor"):
        atv.Evaluate(units="real").set_evaluator(gb).run(_frame())


if hasattr(_cpp._Evaluate, "set_neighbor"):
    # OpenMM 8.6.1.dev-b399af4 Reference GBSAGBnForce, kappa=0, dielectrics
    # 1 and 78.3, real-unit Coulomb constant 138.93545764498222 kJ nm/mol/e².
    # getState energy (kcal/mol) then xyz forces by atom (kcal/mol/Å).
    # Axes are mode, polar/ACE/total, distance, observable in the orders below.
    _PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/gb_n.npy")
    _DISTANCES = [0.9999, 1.0001, 2.8199, 2.8201, 4.13, 9.7999, 9.8001, 10.9999, 11.0001, 11.0]

    @pytest.mark.parametrize("mode", range(3))
    @pytest.mark.parametrize("part", ["polar", "ace", "total"])
    def test_run_matches_directed_screening_and_cutoff_pins(mode, part):
        options = {"gamma": 0.0} if part == "polar" else {}
        gb = GbN([1.0, 2.0, 1.637], [1.0, 1.0, 0.73], _MODES[mode], 11.0 if mode else 0.0, **options)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(12.0, 0.5)).set_evaluator(gb)
        for index, r in enumerate(_DISTANCES):
            a = np.array([35.8 if mode == 2 else 12.0, 12.0, 10.0])
            v = np.array([1.0, 0.0, 0.0]) if r == 11 else np.array([2.0, 1.0, 2.0]) / 3
            xyz = np.array([a, a + r * v, a + np.array([1.17, -1.56, 0.76])]) % 36
            frame = molpy.Frame()
            frame.meta["units_style"] = "real"
            frame.box = molpy.Box.cube(36)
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

    @pytest.mark.parametrize("missing", ["charge", "type_id"])
    def test_run_requires_atom_fields(missing):
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        with pytest.raises((ValueError, RuntimeError), match=missing.split("_")[0]):
            driver.set_evaluator(GbN([1.5], [0.8])).run(_frame(missing=missing))

    @pytest.mark.parametrize("radius", [0.9999, 2.0001])
    def test_run_checks_intrinsic_radius_in_run_lengths(radius):
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        with pytest.raises(ValueError, match="intrinsic radii"):
            driver.set_evaluator(GbN([radius], [0.8])).run(_frame())

    def test_run_rejects_missing_unwrapped_pair():
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0.5))
        with pytest.raises(ValueError, match="whole solute"):
            driver.set_evaluator(GbN([1.5], [0.8])).run(_frame(distance=17, charge=0.0))

    def test_run_rejects_cutoff_covered_only_by_skin():
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(4.5, 0.5))
        with pytest.raises(RuntimeError, match="Verlet skin"):
            driver.set_evaluator(GbN([1.5], [0.8], GbN.Mode.CutoffPeriodic, 5)).run(_frame())

    def test_run_refreshes_charge_and_preserves_symmetry():
        assert GbN.Mode is atv.potentials.GbObc2.Mode
        gb = GbN([1.5], [0.8])
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0)).set_evaluator(gb)
        frame = _frame()
        driver.run(frame)
        assert gb.polar_energy < 0
        previous = gb.born_radii
        previous[0] = -1
        assert gb.born_radii[0] > 0
        frame["atoms"]["charge"][:] = 0
        driver.run(frame)
        assert gb.polar_energy == 0
        assert frame.meta["energy"] == gb.ace_energy > 0
        np.testing.assert_array_equal(frame["atoms"]["fy"], 0)
        np.testing.assert_array_equal(frame["atoms"]["fz"], 0)
        fx = frame["atoms"]["fx"]
        assert fx[0] == -fx[1] != 0
