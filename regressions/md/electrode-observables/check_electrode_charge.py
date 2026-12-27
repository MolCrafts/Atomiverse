"""Replay the fixed-charge JSON lines on stdin through public MD."""

import json
import sys

import molpy
import numpy as np
from atomiverse import ElectrodeChargeObserver, units
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet

previous = None
count = 0
for line in sys.stdin:
    pin = json.loads(line)
    order = pin["electrodes"]
    if order != previous:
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
        obs = ElectrodeChargeObserver(order)
        sim = MD(device="cpu", units="metal").set_observer(obs)
        sim.set_integrator(VelocityVerlet(0.1))
        sim.set_evaluator(FixEfield(0, 0, 0))
        previous = order
    else:
        frame["atoms"].insert("charge", np.array(pin["charges"]))
    sim.run(frame, 1)
    count += 1
    errors = {}
    for field, values in (
        ("totals", obs.total_charges),
        ("prefix", frame.meta["electrode_charge"]),
    ):
        np.testing.assert_allclose(
            values, pin[field], rtol=0, atol=1e-12, equal_nan=False, err_msg=field
        )
        errors[field] = float(np.max(np.abs(np.asarray(values) - pin[field])))
    print(json.dumps(dict(case=count, max_abs_error_e=errors)))

if count != 4:
    raise ValueError(f"Expected 4 electrode cases, received {count}")
