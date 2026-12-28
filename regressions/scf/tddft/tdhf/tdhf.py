"""Replay the Cartesian inputs of tdhf.cpp through the public Python API."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def reference(numbers, xyz, basis, *, box=30.0, gradient=1e-13, guess=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(box)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    for key, column in zip("xyz", zip(*xyz)):
        atoms.insert(key, np.array(column, dtype=np.float64))
    frame["atoms"] = atoms
    rhf = av.RHF(basis, tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = gradient
    if guess is not None:
        rhf.init_guess = guess
    with np.testing.assert_raises_regex(RuntimeError, "no SCF result"):
        av.TDHF(rhf).run(1)
    rhf.run(frame)
    if not rhf.converged():
        raise RuntimeError("RHF failed")
    return rhf


def replay(geom, basis, numbers, xyz, n, k, prefix=False):
    rhf = reference(numbers, xyz, basis)
    solver = av.TDHF(rhf)
    dense = n <= 512
    short, long = (3, k) if prefix else (1, n)
    for channel in av.ExcitationChannel:
        if not prefix:
            for count in (-1, 0, n + 1):
                with np.testing.assert_raises_regex(ValueError, "n_states"):
                    solver.run(count, channel)

        # check.py expects one root, the full spectrum, then k roots for
        # dense cases. The separate prefix run compares three roots with k.
        if prefix or dense:
            first = solver.run(short, channel).energy_ev
            spectrum = solver.run(long, channel).energy_ev
            assert first.shape == (short,) and spectrum.shape == (long,)
            np.testing.assert_allclose(first, spectrum[:short], atol=1e-9, rtol=0)
            if prefix:
                pin = Path(__file__).with_name(f"{geom}-{channel.name}-{n}.json")
                expected = json.loads(pin.read_text())["excitation_ev"][:short]
                np.testing.assert_allclose(first, expected, atol=1e-4, rtol=0)
                print(geom, channel.name, *first)
                continue

        result = solver.run(k, channel)
        assert result.channel == channel and not result.tda and not result.alda
        if dense:
            np.testing.assert_allclose(
                result.energy_ev, spectrum[:k], atol=1e-9, rtol=0
            )
        if geom == "ch2o-tda" and channel == av.ExcitationChannel.singlet:
            tda = av.TDA(rhf).run(3).energy_ev
            np.testing.assert_array_less(result.energy_ev[:3], tda)
            print("TDA first", tda[0])
        for energy, strength, moment in zip(
            result.energy_ev,
            result.oscillator_strength,
            result.transition_dipole_au,
            strict=True,
        ):
            print("TDHF", geom, channel.name, rhf.energy(), energy, strength, *moment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefix", action="store_true", help="check three CH₂O roots separately"
    )
    args = parser.parse_args()
    replay(
        "ch2o-tda",
        "6-31G*",
        [6, 8, 1, 1],
        [
            (0, 0, 0),
            (0, 0, 1.203),
            (0.9345370953, 0, -0.5783091021),
            (-0.9345370953, 0, -0.5783091021),
        ],
        208,
        8,
        args.prefix,
    )
    if args.prefix:
        raise SystemExit
    h = 0.629118
    replay(
        "ch4",
        "STO-3G",
        [6, 1, 1, 1, 1],
        [(0, 0, 0), (h, h, h), (-h, -h, h), (h, -h, -h), (-h, h, -h)],
        20,
        20,
    )
    replay(
        "water3",
        "6-31G*",
        [8, 1, 1] * 3,
        [
            (0, 0, 0),
            (0, 0.7572, 0.5865),
            (0, -0.7572, 0.5865),
            (0, 0, 3),
            (0.7572, 0, 3.5865),
            (-0.7572, 0, 3.5865),
            (3, 0.4, 1),
            (3, 1.1572, 1.5865),
            (3, -0.3572, 1.5865),
        ],
        630,
        1,
    )
    stretched = reference([1, 1], [(0, 0, 0), (0, 0, 1.5)], "STO-3G")
    with np.testing.assert_raises_regex(RuntimeError, "triplet .*unstable"):
        av.TDHF(stretched).run(1, av.ExcitationChannel.triplet)
