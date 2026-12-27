"""The ΔKS timing gate must distinguish roots with similar energies."""

from pathlib import Path
from runpy import run_path

import pytest

runner = Path(__file__).resolve().parents[2] / "benchmarks/compare/delta-ks/run.py"
check_reference = run_path(str(runner))["check_reference"]


def test_check_reference_rejects_swapped_character_at_same_energy():
    pin = dict(
        ground=-10.0,
        excited=-9.9,
        gap=0.1,
        projections=[0.02, 0.64],
        s2=1.0,
        masks=[[0, 1], [1, 0]],
        counts=[1, 1],
    )
    check_reference(pin, pin)
    with pytest.raises(AssertionError):
        check_reference(dict(pin, projections=[0.64, 0.02]), pin)
