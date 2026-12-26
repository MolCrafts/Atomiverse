"""Compare the public Python MD trajectory with the independent JSONL pin."""

import json
import math
import sys

import atomiverse as av
import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import MD, FixEfield
from atomiverse.md.integrator import VelocityVerlet


def check(actual, reference):
    if not math.isclose(
        actual, reference, rel_tol=1e-9, abs_tol=0 if reference else 1e-12
    ):
        raise AssertionError((actual, reference))


prefixes = 0
for line in sys.stdin:
    prefixes += 1
    pin = json.loads(line)
    if pin["step"] == 0:
        n = 3 if pin["ion"] else 2
        frame = molpy.Frame()
        atoms = molpy.Block()
        for axis in ("x", "y"):
            atoms.insert(axis, np.full(n, 20.0))
            atoms.insert("v" + axis, np.zeros(n))
        atoms.insert("z", np.array([18.0, 22.0, 19.0])[:n])
        atoms.insert("vz", np.array([0.0, 0.0, 1.0])[:n])
        atoms.insert("type_id", np.arange(1, n + 1, dtype=np.uint32))
        atoms.insert("mass", np.ones(n))
        atoms.insert("charge", np.array([0.0, 0.0, 0.5])[:n])
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(40.0)
        units.annotate(frame, "metal")
        sim = MD(units="metal")
        sim.set_integrator(VelocityVerlet(0.1))
        sim.set_evaluator(FixEfield(0, 0, 0))
        bo = av.ConstPotBO(1).add_electrode(1, 0).add_electrode(2, 1, 1.5)
        obs = av.ElastanceObserver(bo)
        corr = av.ChargeChargeAutocorr(bo, every=pin["every"], max_lag=2)
        sim.set_observer(bo).set_observer(obs).set_observer(corr)
        sim.run(frame, 0)
        check(corr.n_samples, 0)
    sim.run(frame, 1)
    check(bo.total_charge(0), pin["q"])
    check(bo.total_charge(1), -pin["q"])
    check(bo.neutrality_residual, 0)
    check(bo.matrix_condition, pin["proxy"])
    check(obs.last_condition, pin["condition"])
    check(obs.last_capacitance, pin["cap"])
    check(bo.capacitance, pin["cap"])
    check(corr.n_samples, len(pin["window"]))
    check(corr.C0, pin["variance"])
    for lag, value in enumerate(pin["corr"]):
        check(corr.C_lag(lag), value)
    print(
        json.dumps(
            dict(
                step=pin["step"],
                ion=pin["ion"],
                every=pin["every"],
                q=bo.total_charge(0),
                condition=obs.last_condition,
                cap=obs.last_capacitance,
                corr=[corr.C_lag(i) for i in range(3)],
            )
        )
    )

if prefixes != 27:
    raise ValueError(f"Expected 27 pinned prefixes, received {prefixes}")
