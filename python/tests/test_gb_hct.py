"""Hawkins–Cramer–Truhlar solvent through Evaluate."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from gb_obc_helpers import _frame

GbHct = atv.potentials.GbHct
_MODES = [GbHct.Mode.NoCutoff, GbHct.Mode.CutoffNonPeriodic, GbHct.Mode.CutoffPeriodic]


def test_constructor_preserves_read_only_inputs():
    inputs = {
        "radii": [1.4, 1.7],
        "scales": [0.8, 0.9],
        "mode": GbHct.Mode.CutoffPeriodic,
        "cutoff": 8.0,
        "solute": 2.0,
        "solvent": 65.0,
        "gamma": 1.5,
    }
    gb = GbHct(**inputs)
    for name, value in inputs.items():
        np.testing.assert_equal(getattr(gb, name), value)
        with pytest.raises(AttributeError):
            setattr(gb, name, value)
    gb.radii[0] = gb.scales[0] = 0
    np.testing.assert_array_equal(gb.radii, inputs["radii"])
    np.testing.assert_array_equal(gb.scales, inputs["scales"])


def test_constructor_without_cutoff():
    assert GbHct([1.5], [0.8]).cutoff is None
    assert GbHct([1.5], [0.8], cutoff=None).cutoff is None


@pytest.mark.parametrize("mode", [GbHct.Mode.CutoffNonPeriodic, GbHct.Mode.CutoffPeriodic])
def test_constructor_requires_finite_positive_cutoff(mode):
    assert GbHct([1.5], [0.8], mode, 5).cutoff == 5
    with pytest.raises(ValueError, match="cutoff"):
        GbHct([1.5], [0.8], mode)
    for cutoff in (None, 0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="cutoff"):
            GbHct([1.5], [0.8], mode, cutoff)


@pytest.mark.parametrize("options", [{"kappa": 0.1}, {"SA": "LCPO"}])
def test_constructor_rejects_unsupported_models(options):
    with pytest.raises(TypeError):
        GbHct([1.5], [0.8], **options)


@pytest.mark.parametrize(
    "options", [{"gamma": -1}, {"gamma": np.nan}, {"solvent": 0}, {"solute": np.inf}, {"cutoff": 0}, {"cutoff": 1}]
)
def test_constructor_rejects_invalid_parameters(options):
    with pytest.raises(ValueError, match="GbHct"):
        GbHct([1.5], [0.8], **options)


@pytest.mark.parametrize("mode", _MODES)
def test_run_requires_registered_list(mode):
    gb = GbHct([1.5], [0.8], mode, None if mode == GbHct.Mode.NoCutoff else 5)
    with pytest.raises(RuntimeError, match="neighbor"):
        atv.Evaluate(units="real").set_evaluator(gb).run(_frame())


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
        gb = GbHct([1.0, 2.0, 1.637], [1.0, 1.0, 0.73], _MODES[mode], 10.0 if mode else None, **options)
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

    @pytest.mark.parametrize("missing", ["charge", "type_id"])
    def test_run_requires_atom_fields(missing):
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        with pytest.raises((ValueError, RuntimeError), match=missing.split("_")[0]):
            driver.set_evaluator(GbHct([1.5], [0.8])).run(_frame(missing=missing))

    @pytest.mark.parametrize("radius,scale", [(0.09, 1), (2.5, 1e308)])
    def test_run_checks_converted_parameters(radius, scale):
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        with pytest.raises(ValueError, match="GbHct"):
            driver.set_evaluator(GbHct([radius], [scale])).run(_frame())

    def test_run_rejects_missing_neutral_pair():
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0.5))
        with pytest.raises(ValueError, match="whole solute"):
            driver.set_evaluator(GbHct([1.5], [0.8])).run(_frame(distance=17, charge=0.0))

    def test_run_rejects_cutoff_covered_only_by_skin():
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(4.5, 0.5))
        with pytest.raises(RuntimeError, match="Verlet skin"):
            driver.set_evaluator(GbHct([1.5], [0.8], GbHct.Mode.CutoffPeriodic, 5)).run(_frame())

    def test_run_tracks_radii_by_tag_across_row_exchange():
        assert GbHct.Mode is atv.potentials.GbObc2.Mode
        gb = GbHct([0.79, 2.39], [0.8, 0.9], GbHct.Mode.CutoffNonPeriodic, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0)).set_evaluator(gb)
        frame = _frame(distance=5)
        frame["atoms"]["type_id"][1] = 1
        driver.run(frame)
        tags, radii = gb.radius_tags, gb.born_radii
        assert dict(zip(tags, radii, strict=True)) == pytest.approx({12: 0.7, 7: 2.3}, rel=1e-14)
        for column in ("type_id", "tag", "x", "charge"):
            values = frame["atoms"][column]
            values[:] = values[::-1].copy()
        frame["atoms"]["charge"][:] = 0
        driver.run(frame)
        assert gb.polar_energy == 0
        assert dict(zip(gb.radius_tags, gb.born_radii, strict=True)) == pytest.approx({12: 0.7, 7: 2.3}, rel=1e-14)
        tags[:] = 0
        radii[:] = 0
        assert np.all(gb.born_radii > 0)
        assert sorted(gb.radius_tags) == [7, 12]
