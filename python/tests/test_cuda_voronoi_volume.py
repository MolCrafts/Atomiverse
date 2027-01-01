"""Compare individual cells, including distorted and degenerate faces."""

from itertools import permutations, product

import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_MD")
from atomiverse.md import VoronoiVolume
from test_voronoi_volume import snapshot

pytestmark = pytest.mark.skipif(not hasattr(_cpp, "_CudaMD"), reason="needs ATV_BUILD_CUDA")


def test_volumes_match_cpu_per_row():
    cuda = VoronoiVolume(device="cuda")
    assert isinstance(cuda, _cpp._CudaVoronoiVolume)
    rng = np.random.default_rng(17)
    basis = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
    fcc = np.vstack([basis + shift for shift in product(range(2), repeat=3)]) * 4.07
    lengths = np.array([4.2, 6.5, 9.7])
    cases = [
        (fcc, [8.14] * 3),
        (np.random.default_rng(42).permutation(fcc), [8.14] * 3),
        (fcc + rng.uniform(-0.08, 0.08, fcc.shape), [8.14] * 3),
        (rng.random((23, 3)) * lengths, lengths),
    ]
    cases.extend(([[x, 2, 2] for x in order], [10, 4, 4]) for order in permutations([0, 2, 5]))
    for points, box in cases:
        frame = snapshot(points, box)
        cpu = VoronoiVolume().volumes(frame)
        gpu = cuda.volumes(frame)
        assert np.all(np.isfinite(cpu)) and min(cpu) > 0
        np.testing.assert_allclose(sum(cpu), np.prod(box), rtol=1e-10, atol=0)
        assert np.all(np.isfinite(gpu)) and min(gpu) > 0
        np.testing.assert_allclose(gpu, cpu, rtol=1e-9, atol=0)
        np.testing.assert_allclose(sum(gpu), np.prod(box), rtol=1e-10, atol=0)
