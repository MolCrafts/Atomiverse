"""Direct RPA comparison checks independent of either solver."""

import numpy as np
import pytest

from benchmarks.compare.direct_rpa import _check_spectrum
from benchmarks.scf.hf import ScientificFailure


def test_check_spectrum_requires_all_ordered_positive_roots():
    _check_spectrum(np.array([1.0, 2.0]), 2, 4.0, -0.5, -1.5, -1.0)
    for roots in ([1.0], [2.0, 1.0], [0.0, 3.0], [1.0, np.nan]):
        with pytest.raises(ScientificFailure, match="spectrum"):
            _check_spectrum(np.array(roots), 2, 4.0, -0.5, -1.5, -1.0)


def test_check_spectrum_checks_both_energy_identities():
    roots = np.array([1.0, 2.0])
    with pytest.raises(ScientificFailure, match="plasmon"):
        _check_spectrum(roots, 2, 4.0 + 3e-12, -0.5, -1.5, -1.0)
    with pytest.raises(ScientificFailure, match="total"):
        _check_spectrum(roots, 2, 4.0, -0.5, -1.5 + 2e-12, -1.0)
