"""Replay the analytic pins through local Python MD."""

import json
import math

import molpy
import numpy as np
from atomiverse import NeighborList, PairLJCut
from atomiverse.md import MD, ClassicalPolarization
from atomiverse.md.integrator import VelocityVerlet

for cubic in (False, True):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.ortho([20.0] * 3 if cubic else [8.0, 10.0, 12.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("charge", np.array([1.0, -1.0]))
    positions = [(0, 0), (0, 0), (12, 8)] if cubic else [(7.5, 3), (0.5, 4), (11.5, 5)]
    for axis, pair, sign in zip("xyz", positions, (1, -1, 1)):
        atoms.insert(axis, np.array(pair, dtype=float))
        atoms.insert("v" + axis, np.array([0 if cubic else sign, 0.0]))
        atoms.insert("i" + axis, np.array([0, 0 if cubic else -sign], dtype=np.int32))
    frame["atoms"] = atoms
    sim = MD(units="metal")
    sim.set_integrator(VelocityVerlet(1.0))
    sim.set_neighbor(NeighborList(2.0, 0.3))
    sim.set_evaluator(PairLJCut(0.0, 1.0, 2.0))
    pol = ClassicalPolarization()
    sim.set_observer(pol)
    pins = [(0, 0, 4)] if cubic else [(13.5, -14.5, 19.5), (14.5, -15.5, 20.5)]
    for step, moment in enumerate(pins, 1):
        sim.run(frame, 1)
        expected = [*moment, *(x / (8000 if cubic else 960) for x in moment)]
        actual = [*pol.dipole, *pol.polarization]
        errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
        print(json.dumps(dict(cubic=cubic, step=step, actual=actual, errors=errors)))
        if not all(math.isfinite(e) and e <= 1e-14 for e in errors):
            raise SystemExit("charge moment or polarization exceeds 1e-14")
