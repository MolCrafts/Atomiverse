"""Replay the Cartesian inputs of tdhf.cpp through the public Python API."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def reference(numbers, xyz, basis, cuda=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    for key, column in zip("xyz", zip(*xyz)):
        atoms.insert(key, np.array(column, dtype=np.float64))
    frame["atoms"] = atoms
    rhf = (av.CudaRHF if cuda else av.RHF)(basis, tol=1e-12, max_iter=200)
    if not cuda:
        rhf.conv_tol_grad = 1e-13
    missing = "converged standalone RHF" if cuda else "no SCF result"
    with np.testing.assert_raises_regex(RuntimeError, missing):
        av.TDHF(rhf).run(1)
    rhf.run(frame)
    if not rhf.converged():
        raise RuntimeError("RHF failed")
    return rhf


def replay(geom, basis, numbers, xyz, n, k, prefix=False, cuda=False):
    rhf = reference(numbers, xyz, basis, cuda)
    # The CPU runtime initializes diagnostic logging. Prepare the independent
    # CIS reference before the first CUDA response so every root is logged.
    if geom == "ch2o-tda" and not prefix:
        cis_ref = reference(numbers, xyz, basis) if cuda else rhf
        tda = av.TDA(cis_ref).run(3).energy_ev
    solver = av.TDHF(rhf)
    dense = n <= 512
    short, long = (3, k) if prefix else (1, n)
    channels = [av.ExcitationChannel.singlet] if geom == "znh2" else av.ExcitationChannel
    for channel in channels:
        if not prefix:
            for count in (-1, 0, n + 1):
                error = "root count" if cuda else "n_states"
                with np.testing.assert_raises_regex(ValueError, error):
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
    parser.add_argument("--cuda", action="store_true", help="use CudaRHF and include ZnH₂")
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
        cuda=args.cuda,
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
        cuda=args.cuda,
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
        cuda=args.cuda,
    )
    if args.cuda:
        replay(
            "znh2",
            "def2-TZVPPD-Cartesian",
            [30, 1, 1],
            [(0, 0, 0), (0, 0, 1.5), (0.25, 0, -1.5)],
            16 * (119 - 16),
            3,
            cuda=True,
        )
    stretched = reference([1, 1], [(0, 0, 0), (0, 0, 1.5)], "STO-3G", args.cuda)
    unstable = r"unstable A\+B" if args.cuda else "triplet .*unstable"
    with np.testing.assert_raises_regex(RuntimeError, unstable):
        av.TDHF(stretched).run(1, av.ExcitationChannel.triplet)
