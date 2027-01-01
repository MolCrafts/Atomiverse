"""Check explicit CUDA dispatch and input row order."""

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
    assert isinstance(cuda, VoronoiVolume)
    assert isinstance(cuda._cpp, _cpp._CudaVoronoiVolume)
    frame = snapshot([[5, 2, 2], [0, 2, 2], [2.25, 2, 2]])
    cpu = VoronoiVolume().volumes(frame)
    gpu = cuda.volumes(frame)
    np.testing.assert_allclose(gpu, cpu, rtol=1e-9, atol=0)
