"""Public isotropic remapping across calls on the same Frame."""

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as av
from atomiverse._binding import _cpp


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"]
)
def test_run_continues_isotropic_dilation(device, argon_frame):
    # Spacing exceeds the cutoff, so the pressure stays zero on both steps.
    sim = av.MD(device=device, units="lj")
    sim.set_integrator(av.VelocityVerlet(0.01))
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1, 1, 2.5, energy_shift=True))
    sim.set_barostat(av.BerendsenBarostat(-2.0, 0.5, 0.01, 4.0))
    edges = np.array(argon_frame.box.lengths)
    initial = {axis: np.sort(argon_frame["atoms"][axis]) for axis in "xyz"}
    for step in (1, 2):
        sim.run(argon_frame, 1)
        factor = 1.01 ** (step / 3)
        np.testing.assert_allclose(
            argon_frame.box.lengths, edges * factor, rtol=1e-9, atol=0
        )
        for axis in "xyz":
            np.testing.assert_allclose(
                np.sort(argon_frame["atoms"][axis]),
                initial[axis] * factor,
                rtol=1e-9,
                atol=0,
            )
