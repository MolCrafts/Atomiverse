"""``MD.enable_profiling`` / ``MD.profile`` on both devices.

The profile is a measurement of the run (docs/developer/profiling.md):
``enable_profiling(level)`` picks what ``run()`` records and clears the
samples so far; ``profile()`` returns the parsed ``atomiverse.profile/1``
document. These tests check its structure, never a timing value.
"""

from __future__ import annotations

import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp, extension_available

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, InitVelocity
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

_HAS_CUDA_MD: bool = extension_available() and hasattr(_cpp, "_CudaMD")
_CATEGORIES = {
    "pair",
    "bond",
    "kspace",
    "neigh",
    "comm",
    "output",
    "modify",
    "electronic",
    "other",
}
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not _HAS_CUDA_MD, reason="needs ATV_BUILD_CUDA"),
    ),
]


def _lj_md(device: str) -> MD:
    cutoff = 8.5
    sim = MD(device=device)
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_observer(InitVelocity(10.0, 42))
    sim.set_neighbor(NeighborList(cutoff))
    sim.set_evaluator(LJCut(0.0104, 3.4, cutoff))
    return sim


@pytest.mark.parametrize("device", _DEVICES)
def test_profile_lists_component_sites_after_run(device, argon_frame):
    sim = _lj_md(device)
    sim.enable_profiling("components")
    sim.run(argon_frame, 3)
    profile = sim.profile()
    assert profile["schema"] == "atomiverse.profile/1"
    assert profile["backend"] == device
    assert profile["level"] == "components"
    assert profile["steps"] == 3
    assert profile["sites"], "a profiled run records component sites"
    for site in profile["sites"]:
        assert site["category"] in _CATEGORIES
        assert site["key"].startswith("md/")
    pair = [s for s in profile["sites"] if s["category"] == "pair"]
    assert pair and sum(s["calls"] for s in pair) > 0


@pytest.mark.parametrize("device", _DEVICES)
def test_profile_is_empty_before_run(device):
    profile = _lj_md(device).profile()
    assert profile["schema"] == "atomiverse.profile/1"
    assert profile["sites"] == []
    assert profile["steps"] == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_enable_profiling_off_records_no_samples(device, argon_frame):
    sim = _lj_md(device)
    sim.enable_profiling("off")
    sim.run(argon_frame, 2)
    profile = sim.profile()
    assert profile["level"] == "off"
    assert all(site["calls"] == 0 for site in profile["sites"])


@pytest.mark.parametrize("device", _DEVICES)
def test_enable_profiling_rejects_unknown_level(device):
    with pytest.raises(ValueError, match="unknown profile level"):
        _lj_md(device).enable_profiling("verbose")
