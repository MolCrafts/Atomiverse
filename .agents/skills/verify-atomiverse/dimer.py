#!/usr/bin/env python3
"""Evaluate the single radial dimer used by pairs.cpp with the Python API."""

import argparse
import json
import os

import molpy
import numpy as np
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import WCA, Morse, Yukawa

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=("cpu", "cuda"))
parser.add_argument("style", choices=("wca", "morse", "yukawa"))
args = parser.parse_args()

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
tags = np.arange(2, dtype=np.int32)
atoms.insert("tag", tags)
atoms.insert("mass", np.ones(2))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("atomic_number", np.full(2, 6, dtype=np.uint64))
for axis, delta in zip("xyz", (0.75, 0.5, 0.25), strict=True):
    atoms.insert(axis, 4.0 + tags * delta)
frame["atoms"] = atoms

driver = MD(device=args.device, units="lj")
driver.set_integrator(VelocityVerlet(1e-5))
driver.enable_profiling("off")
driver.set_neighbor(NeighborList(3.0, 0.3))
pairs = {"wca": WCA(1, 1), "morse": Morse(1.5, 2, 1.1, 3), "yukawa": Yukawa(2, 0.8, 3)}
driver.set_evaluator(pairs[args.style])
if args.device == "cuda":
    driver.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
driver.run(frame, 0)
atoms = frame["atoms"]
rows = np.argsort(atoms["tag"])
np.testing.assert_array_equal(atoms["tag"][rows], [0, 1])
forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
values = [frame.meta["energy"], *forces[rows].ravel(), *frame.meta["stress"]]
print(json.dumps(values, allow_nan=False))
