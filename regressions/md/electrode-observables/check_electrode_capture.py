"""Replay prescribed trajectories and check per-electrode molpy analysis."""

import argparse
import json
import platform
import sys
from importlib.metadata import version

import numpy as np
from check_electrode_charge import experiment
from molpy.compute import Correlator


def check(pin, steps, rows):
    np.testing.assert_array_equal(steps, pin["steps"])
    a = np.asarray(rows, dtype=float)
    expected = np.asarray(pin["totals"])
    np.testing.assert_equal(a.shape, expected.shape)
    np.testing.assert_allclose(a, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(a[expected == 0], 0)
    n = len(pin["corr"])
    result = Correlator(
        "product", n - 1, mean="subtract", reduction="per_item"
    ).compute(a=np.ascontiguousarray(a[-n:, :, None]), dt=pin["every"] * 0.1)
    ref = np.asarray(pin["corr"])
    nz = ref != 0
    np.testing.assert_allclose(result.values[nz], ref[nz], rtol=1e-9, atol=0)
    np.testing.assert_allclose(result.values[~nz], 0, rtol=0, atol=1e-12)
    cap = result.values[0] / (300 * 1.380649e-23 / 1.602176634e-19)
    np.testing.assert_allclose(
        cap, pin["capacitance"], rtol=0, atol=1e-14 if n == 4 else 1e-12
    )
    return np.max(abs(a - expected)), np.max(abs(result.values - ref))


def replay(device, pins):
    output = []
    for pin in pins:
        inputs = pin["inputs"]
        schedules = [[1] * len(inputs)]
        if inputs.count(inputs[0]) == len(inputs):
            schedules.extend([[len(inputs)], [1, 3, 5]])
        for chunks in schedules:
            frame, sim, obs = experiment(
                device, dict(pin, charges=inputs[0]), pin["every"]
            )
            sim.run(frame, 0)
            offset = 0
            for count in chunks:
                frame["atoms"].insert("charge", np.array(inputs[offset]))
                sim.run(frame, count)
                offset += count
            steps, rows = obs.sample_steps, obs.sample_charges
            dq, dc = check(pin, steps, rows)
            print(
                json.dumps(
                    dict(
                        device=device,
                        steps=steps,
                        chunks=chunks,
                        max_charge_error=dq,
                        max_covariance_error=dc,
                    )
                )
            )
            output.extend(np.ravel(rows))
            for labels, data in (
                (steps, [r[::-1] for r in rows]),
                (steps[:1] + steps[2:], rows[:1] + rows[2:]),
                ([steps[0]] + [s + 1 for s in steps[1:]], rows),
            ):
                try:
                    check(pin, labels, data)
                except AssertionError:
                    continue
                raise AssertionError("corrupted trajectory accepted")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    device = parser.parse_args().device
    print(
        json.dumps(
            dict(python=platform.python_version(), molpy=version("molcrafts-molpy"))
        )
    )
    pins = [json.loads(line) for line in sys.stdin]
    if len(pins) != 6:
        raise ValueError("Expected six prescribed histories")
    if device == "both":
        np.testing.assert_allclose(
            replay("cuda", pins), replay("cpu", pins), rtol=1e-9, atol=0
        )
    else:
        replay(device, pins)
