"""Replay the archived parallel plate and its controls through public MD."""

import json
import math
import sys

import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import MD, CapacitanceChargeFluctuation, FixEfield
from atomiverse.md.integrator import VelocityVerlet

count = 0
for line in sys.stdin:
    pin = json.loads(line)
    n = pin["n"]
    if n == 1:
        atoms = molpy.Block()
        atoms.insert("x", np.tile(np.arange(4, dtype=float), 2))
        atoms.insert("y", np.zeros(8))
        atoms.insert("z", np.repeat([0.0, 10.0], 4))
        atoms.insert("mass", np.full(8, 12.0))
        atoms.insert("type_id", np.repeat([1, 2], 4).astype(np.uint32))
        frame = molpy.Frame()
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        units.annotate(frame, "metal")
        obs = CapacitanceChargeFluctuation(pin["order"], 300, pin["voltage"])
        sim = MD(units="metal").set_observer(obs)
        sim.set_integrator(VelocityVerlet(0.1))
        sim.set_evaluator(FixEfield(0, 0, 0))
    if n <= 4:
        q = pin["left"] / 4
        frame["atoms"].insert("charge", np.repeat([q, -q], 4))
    sim.run(frame, 1)
    np.testing.assert_equal(obs.n_samples, n)
    actual = [
        obs.mean_charge,
        obs.charge_variance,
        obs.differential_capacitance,
        frame.meta["capacitance_diff"],
        obs.total_charge(0),
        obs.total_charge(1),
        *frame.meta["electrode_charge"],
    ]
    expected = [
        pin["mean"],
        pin["variance"],
        pin["metal"],
        pin["metal"],
        *pin["totals"],
        *pin["totals"],
        0,
    ]
    if pin["voltage"]:
        actual.extend([obs.integral_capacitance, frame.meta["capacitance_integral"]])
        expected.extend([pin["integral"]] * 2)
    elif (
        not math.isnan(obs.integral_capacitance) or "capacitance_integral" in frame.meta
    ):
        raise ValueError("Integral capacitance must be disabled at zero voltage")
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)
    if n == 4:
        np.testing.assert_allclose(
            [pin["lj"], pin["archived"], pin["metal"]],
            [0.01 / 300, 0.38681727072485284, 0.3868172707183361],
            atol=1e-14,
            rtol=0,
        )
    count += 1
    print(
        json.dumps(
            dict(pin, max_abs_error=float(max(abs(np.subtract(actual, expected)))))
        )
    )
if count != 15:
    raise ValueError(f"Expected 15 samples, received {count}")
