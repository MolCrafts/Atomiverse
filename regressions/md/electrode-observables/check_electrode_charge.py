"""Replay the fixed-charge JSON lines on stdin through public MD."""

import argparse
import json
import sys

import molpy
import numpy as np
from atomiverse import ElectrodeChargeObserver, units
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet


def experiment(device, pin, every=0):
    n = len(pin["types"])
    atoms = molpy.Block()
    for axis in "xy":
        atoms.insert(axis, np.full(n, 20.0))
    atoms.insert("z", np.arange(n, dtype=float) + 10)
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.array(pin["types"], dtype=np.uint32))
    atoms.insert("charge", np.array(pin["charges"]))
    frame = molpy.Frame()
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    units.annotate(frame, "metal")
    obs = ElectrodeChargeObserver(pin["electrodes"], capture_every=every, device=device)
    sim = MD(device=device, units="metal").set_observer(obs)
    sim.set_integrator(VelocityVerlet(0.1))
    sim.set_evaluator(FixEfield(0, 0, 0))
    return frame, sim, obs


def replay(device, pins):
    samples = []
    previous = None
    for count, pin in enumerate(pins, 1):
        order = pin["electrodes"]
        if order != previous:
            frame, sim, obs = experiment(device, pin)
            previous = order
        else:
            frame["atoms"].insert("charge", np.array(pin["charges"]))
        sim.run(frame, 1)
        np.testing.assert_equal(obs.n_electrodes, len(order))
        indices = range(len(order))
        np.testing.assert_array_equal([obs.electrode_type(i) for i in indices], order)
        errors = {}
        totals = np.asarray(obs.total_charges)
        prefix = np.asarray(frame.meta["electrode_charge"])
        for field, values, size in (
            ("totals", totals, len(order)),
            ("prefix", prefix, 3),
        ):
            expected = np.asarray(pin[field])
            np.testing.assert_equal(values.shape, (size,))
            np.testing.assert_equal(expected.shape, (size,))
            np.testing.assert_array_equal(np.isfinite(values), True)
            np.testing.assert_allclose(
                values, expected, rtol=0, atol=1e-12, equal_nan=False, err_msg=field
            )
            np.testing.assert_array_equal(values[expected == 0], 0)
            errors[field] = float(np.max(np.abs(values - expected)))
        np.testing.assert_array_equal([obs.total_charge(i) for i in indices], totals)
        print(json.dumps(dict(device=device, case=count, max_abs_error_e=errors)))
        samples.extend((totals, prefix))
    return np.concatenate(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    device = parser.parse_args().device
    pins = [json.loads(line) for line in sys.stdin]
    if len(pins) != 4:
        raise ValueError(f"Expected 4 electrode cases, received {len(pins)}")
    if device == "both":
        cpu = replay("cpu", pins)
        cuda = replay("cuda", pins)
        np.testing.assert_allclose(cuda, cpu, rtol=1e-9, atol=0)
    else:
        replay(device, pins)
