#!/usr/bin/env python3
"""Read compare.py's stream and emit OpenMM units in original particle order."""

import argparse
import os
import sys
from itertools import islice

import atomiverse as av
import molpy
import numpy as np
from atomiverse.units import from_style

# Reserve the numeric stream for the comparator. Native driver diagnostics
# use the process stdout descriptor independently of Python's print().
results = os.fdopen(os.dup(sys.stdout.fileno()), "w")
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

tokens = iter(sys.stdin.read().split())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", choices=("obc1", "obc2"), default="obc2")
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
if args.device == "cuda":
    from atomiverse.potentials import cuda as terms
else:
    terms = av
model = terms.GbObc1 if args.model == "obc1" else terms.GbObc2
mode = model.Mode
for count in tokens:
    n = int(count)
    nt, bonded = map(int, islice(tokens, 2))
    box, cutoff, gamma, solute, solvent, k = map(float, islice(tokens, 6))
    types = np.fromiter(tokens, float, count=2 * nt).reshape(nt, 2)
    particles = np.fromiter(tokens, float, count=5 * n).reshape(n, 5)
    cutoff *= 10  # nm to Å for both the potential and the neighbor list
    factor = (
        from_style("real").coulomb_constant * 0.4184 * (1 / solvent - 1 / solute) / k
    )
    gb = model(
        10 * types[:, 0],
        types[:, 1],
        mode.CutoffPeriodic
        if box
        else mode.CutoffNonPeriodic
        if cutoff
        else mode.NoCutoff,
        cutoff,
        solute * factor,
        solvent * factor,
        gamma,
    )
    driver = av.Evaluate(device=args.device, units="real").set_evaluator(gb)
    if cutoff:
        driver.set_neighbor(av.NeighborList(cutoff, 0.5))

    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(10 * box if box else 40)
    order = np.arange(n)
    if os.getenv("GB_PERMUTE"):
        order = order[::-1]
    if bonded:
        bonds = molpy.Block()
        for key, row in zip(("atomi", "atomj", "type_id"), [*np.argsort(order)[:2], 0]):
            bonds.insert(key, np.array([row], dtype=np.uint64))
        frame["bonds"] = bonds

    for prime in [True, False] if n >= 31 else [False]:
        rows = particles[order]
        if prime:
            rows[order == 0, 1] = 0
            rows[order == 0, 2] += 0.1
        atoms = molpy.Block()
        atoms.insert("tag", (n - order).astype(np.int32))
        atoms.insert("type_id", rows[:, 0].astype(np.uint64))
        atoms.insert("charge", rows[:, 1].copy())
        for key, col in zip("xyz", rows[:, 2:].T):
            atoms.insert(key, 10 * col)
        frame["atoms"] = atoms
        driver.run(frame)
        order = n - np.asarray(frame["atoms"]["tag"])

    forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    print(
        4.184 * frame.meta["energy"],
        4.184 * gb.polar_energy,
        4.184 * gb.ace_energy,
        *(0.1 * gb.born_radii[np.argsort(n - gb.radius_tags)]),
        *(41.84 * forces[np.argsort(order)].ravel()),
        *(4.184 * np.asarray(frame.meta["stress"])),
        file=results,
        flush=True,
    )
    del driver
