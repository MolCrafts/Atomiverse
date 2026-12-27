"""Public isotropic remapping across calls on the same Frame."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as av
from atomiverse._binding import _cpp


devices = ["cpu"]
if hasattr(_cpp, "_CudaMD"):
    devices.append("cuda")


@pytest.mark.parametrize(
    "device,binary",
    [
        (device, binary)
        for device in devices
        for binary in (False, True)
        if binary or device == "cpu" or _cpp._cuda_precision == "double"
    ],
)
def test_run_continues_isotropic_dilation(device, binary, argon_frame):
    dt, target = 0.01, -2.0
    if binary:
        # At zero pressure, 1 + (1/64)(217/4)/(0.5 * 4) = (9/8)^3.
        # Both remaps of the 0, 4 lattice are exact even in float32.
        dt, target = 1 / 64, -217 / 4
        argon_frame.box = molpy.Box.cube(8)
        atoms = argon_frame["atoms"]
        for axis in "xyz":
            atoms[axis][:] = np.ceil(atoms[axis])
        argon_frame["atoms"] = atoms

    # Spacing exceeds the cutoff, so the pressure stays zero on both steps.
    sim = av.MD(device=device, units="lj")
    sim.set_integrator(av.VelocityVerlet(dt))
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1, 1, 2.5, energy_shift=True))
    sim.set_barostat(av.BerendsenBarostat(target, 0.5, dt, 4.0))
    edges = np.array(argon_frame.box.lengths)
    initial = {axis: np.sort(argon_frame["atoms"][axis]) for axis in "xyz"}
    for step in (1, 2):
        sim.run(argon_frame, 1)
        factor = (9 / 8) ** step if binary else 1.01 ** (step / 3)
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
