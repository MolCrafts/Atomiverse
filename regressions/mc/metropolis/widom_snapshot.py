"""Replay the reduced-unit Widom free-volume pin in REFERENCE.md."""

import json
import math

import molpy
import numpy as np

import atomiverse as av

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0.0], dtype=np.float64))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(12.0)

trials = 500_000
temperature = 298.15
p = 0.9806074527556186
bound = 5 * 0.00019502039050189535
mu_ref = 5.838686236569438

# Using the particle radius instead of the exclusion distance must fail.
for diameter in (2.0, 1.0):
    w = av.Widom(temperature, diameter, trials, 20260723, av.WidomPotential.hard_sphere)
    w.sample(frame)
    passed = abs(w.boltzmann_avg - p) <= bound
    print(
        json.dumps(
            dict(
                diameter=diameter,
                attempts=w.n_insertions,
                avg=w.boltzmann_avg,
                mu_ex=w.mu_ex,
                probability_pass=passed,
            )
        )
    )
    assert w.n_insertions == trials
    if diameter == 2.0:
        assert passed
        assert abs(w.mu_ex - mu_ref) < 0.002 * temperature
    else:
        assert not passed
