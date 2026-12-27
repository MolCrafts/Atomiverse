"""Minima hopping binding and validation."""
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER", "ATV_BUILD_MD")

import atomiverse as av
from atomiverse.minimizer import MinimaHopping


def test_constructor_and_read_only_state():
    assert av.MinimaHopping is MinimaHopping
    with pytest.raises(TypeError, match="CPU Minimize"):
        MinimaHopping(None, 0.001, 1, 1)
    with pytest.raises(ValueError, match="positive"):
        MinimaHopping(av.Minimize(), 0, 1, 1)
    search = MinimaHopping(av.Minimize(), 0.001, 1, 1)
    with pytest.raises(AttributeError):
        search.threshold = 0


def test_run_requires_complete_schedule(argon_frame):
    search = MinimaHopping(av.Minimize(), 0.001, 1, 1)
    with pytest.raises(ValueError, match="one velocity Frame"):
        search.run(argon_frame, 1, [])
