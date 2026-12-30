"""OBC-I parameter units, borrowed method lifetime and snapshot ownership."""

import gc
import math

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.potentials import GbObc1
from gb_obc_helpers import _frame


def test_constructor_validates_screens():
    assert atv.potentials.GbObc1 is GbObc1
    assert GbObc1.Mode is atv.potentials.GbObc2.Mode
    with pytest.raises(ValueError, match="GbObc1"):
        GbObc1([1.5], [-1])


if hasattr(_cpp._Evaluate, "set_neighbor"):

    @pytest.mark.parametrize("missing", ["charge", "type_id"])
    def test_run_requires_atom_fields(missing):
        with pytest.raises((ValueError, RuntimeError), match=missing.split("_")[0]):
            atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6, 0.5)).set_evaluator(
                GbObc1([1.5], [0.8])
            ).run(_frame(missing=missing))

    def test_set_evaluator_retains_temporary_and_uses_ace_default():
        driver = (
            atv.Evaluate(units="real")
            .set_neighbor(atv.neighbor.NeighborList(6, 0.5))
            .set_evaluator(GbObc1([1.5], [0.8]))
        )
        gc.collect()
        frame = _frame()
        driver.run(frame)
        explicit = GbObc1([1.5], [0.8], gamma=28.3919551 / (4 * math.pi), kappa=0.0)
        atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(6, 0.5)).set_evaluator(explicit).run(_frame())
        assert frame.meta["energy"] == pytest.approx(explicit.polar_energy + explicit.ace_energy, rel=1e-13)

    def test_run_excludes_boundary_and_copies_tagged_radii():
        gb = GbObc1([1.5], [0.8], GbObc1.Mode.CutoffNonPeriodic, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        driver.set_evaluator(gb).run(_frame(distance=5))
        tags, radii = gb.radius_tags, gb.born_radii
        np.testing.assert_array_equal(tags, [12, 7])
        tags[0] = 99
        assert gb.radius_tags[0] == 12
        driver.run(_frame(distance=3, charge=0.0))
        np.testing.assert_allclose(radii, 1.41, rtol=1e-14)
        assert np.all(gb.born_radii > radii)

    def test_run_rejects_cutoff_covered_only_by_skin():
        gb = GbObc1([1.5], [0.8], GbObc1.Mode.CutoffNonPeriodic, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(4.5, 0.5))
        with pytest.raises(RuntimeError, match="Verlet skin is not interaction coverage"):
            driver.set_evaluator(gb).run(_frame(distance=3))
