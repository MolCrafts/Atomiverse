"""Public OBC-II binding and borrowed Evaluate lifetime."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.potentials import GbObc2
from gb_obc_helpers import _frame


def test_constructor_checks_type_tables():
    assert atv.potentials.GbObc2 is GbObc2
    with pytest.raises(ValueError, match="each type"):
        GbObc2([1.5], [])


def test_single_point_requires_charges():
    with pytest.raises(RuntimeError, match="charge"):
        atv.single_point(_frame(missing="charge"), GbObc2([1.5], [0.8]))


def test_run_cutoff_requires_list():
    gb = GbObc2([1.5], [0.8], GbObc2.Mode.CutoffPeriodic, 5)
    with pytest.raises(RuntimeError, match="neighbor"):
        atv.Evaluate(units="real").set_evaluator(gb).run(_frame())


if hasattr(_cpp._Evaluate, "set_neighbor"):

    def test_set_evaluator_retains_temporary_with_defaults():
        driver = (
            atv.Evaluate(units="real")
            .set_neighbor(atv.neighbor.NeighborList(6, 0.5))
            .set_evaluator(GbObc2([1.5], [0.8]))
        )
        gc.collect()
        frame = _frame()
        driver.run(frame)
        explicit = GbObc2([1.5], [0.8], GbObc2.Mode.NoCutoff, 0, 1, 78.3, 2.25936, 0.0)
        atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6, 0.5)).set_evaluator(explicit).run(_frame())
        assert frame.meta["energy"] == pytest.approx(explicit.polar_energy + explicit.ace_energy)

    @pytest.mark.parametrize("missing", ["charge", "type_id"])
    def test_run_requires_atom_fields(missing):
        driver = (
            atv.Evaluate(units="real")
            .set_neighbor(atv.neighbor.NeighborList(6, 0.5))
            .set_evaluator(GbObc2([1.5], [0.8]))
        )
        with pytest.raises((ValueError, RuntimeError), match=missing.split("_")[0]):
            driver.run(_frame(missing=missing))

    @pytest.mark.parametrize("mode", [GbObc2.Mode.CutoffNonPeriodic, GbObc2.Mode.CutoffPeriodic])
    def test_run_inclusive_cutoff_with_zero_skin(mode):
        gb = GbObc2([1.5], [0.8], mode, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        with pytest.raises(ValueError, match="positive neighbor skin"):
            driver.set_evaluator(gb).run(_frame(distance=5, charge=0.0))

        # Neutral atoms still screen one another at the cutoff.
        full = GbObc2([1.5], [0.8])
        atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6, 0.5)).set_evaluator(full).run(
            _frame(distance=5, charge=0.0)
        )
        wider = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5.5, 0))
        wider.set_evaluator(gb).run(_frame(distance=5, charge=0.0))
        assert gb.ace_energy == pytest.approx(full.ace_energy, abs=1e-12)

    def test_run_refreshes_charges_and_preserves_snapshots():
        gb = GbObc2([1.5], [0.8])
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6, 0.5)).set_evaluator(gb)
        driver.run(_frame())
        radii, tags = gb.born_radii, gb.radius_tags
        np.testing.assert_array_equal(tags, [12, 7])
        original = radii.copy()
        tags[0] = 99
        assert gb.radius_tags[0] == 12
        assert gb.polar_energy < 0
        driver.run(_frame(distance=5.0, charge=0.0))
        assert gb.polar_energy == 0
        assert gb.ace_energy > 0
        assert np.all(gb.born_radii < original)
        np.testing.assert_array_equal(radii, original)
