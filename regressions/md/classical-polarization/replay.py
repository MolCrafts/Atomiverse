"""Replay the analytic pins through local Python MD, optionally with CUDA."""

import argparse
import json
import math

import molpy
import numpy as np
from atomiverse import NeighborList, PairLJCut
from atomiverse.md import MD, ClassicalPolarization
from atomiverse.md.integrator import VelocityVerlet


def replay(case, split, device):
    cubic = case == "cubic"
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    velocity = (1, -1, 1)
    if case == "tilted":
        frame.box = molpy.Box.from_lengths_tilts([8, 10, 12], [2, -1, 2])
        positions = [(107 / 16, 4.5), (2.5, 6), (11.25, 6)]
        velocity = (5 / 8, -1, 1.5)
        pins = [(125 / 16, -12.5, 18.75), (135 / 16, -13.5, 20.25)]
    elif cubic:
        frame.box = molpy.Box.ortho([20.0] * 3)
        positions = [(0, 0), (0, 0), (12, 8)]
        velocity = (0, 0, 0)
        pins = [(0, 0, 4)]
    else:
        frame.box = molpy.Box.ortho([8.0, 10.0, 12.0])
        positions = [(7.5, 3), (0.5, 4), (11.5, 5)]
        pins = [(13.5, -14.5, 19.5), (14.5, -15.5, 20.5)]
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("charge", np.array([1.0, -1.0]))
    signs = (0, 0, 0) if cubic else (1, -1, 1)
    for axis, pair, v, sign in zip("xyz", positions, velocity, signs, strict=True):
        atoms.insert(axis, np.array(pair, dtype=float))
        atoms.insert("v" + axis, np.array([v, 0.0]))
        atoms.insert("i" + axis, np.array([0, -sign], dtype=np.int32))
    frame["atoms"] = atoms
    sim = MD(units="metal", device=device)
    sim.set_integrator(VelocityVerlet(1.0))
    sim.set_neighbor(NeighborList(2.0, 0.3))
    sim.set_evaluator(PairLJCut(0.0, 1.0, 2.0))
    pol = ClassicalPolarization(device=device)
    sim.set_observer(pol)
    for step in range(1, len(pins) + 1) if split else [len(pins)]:
        sim.run(frame, 1 if split else step)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        images = [atoms["i" + axis][order].tolist() for axis in "xyz"]
        np.testing.assert_array_equal(images, [[s, -s] for s in signs])
        moment = pins[step - 1]
        expected = [*moment, *(x / (8000 if cubic else 960) for x in moment)]
        actual = [*pol.dipole, *pol.polarization]
        np.testing.assert_array_equal(pol.polarization, [pol.px, pol.py, pol.pz])
        errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
        print(
            json.dumps(
                dict(
                    device=device,
                    case=case,
                    split=split,
                    step=step,
                    images=images,
                    actual=actual,
                    errors=errors,
                )
            )
        )
        for e, pin in zip(errors, expected, strict=True):
            if not math.isfinite(e) or e > (1e-14 if pin else 0):
                raise SystemExit("charge moment or polarization differs from pin")
        yield actual


parser = argparse.ArgumentParser()
parser.add_argument(
    "--cuda", action="store_true", help="also check FP64 CUDA against CPU"
)
args = parser.parse_args()
for case in ("orthorhombic", "tilted", "cubic"):
    for split in [False] if case == "cubic" else [False, True]:
        cpu = list(replay(case, split, "cpu"))
        if args.cuda:
            np.testing.assert_allclose(
                list(replay(case, split, "cuda")), cpu, rtol=1e-9, atol=0
            )
