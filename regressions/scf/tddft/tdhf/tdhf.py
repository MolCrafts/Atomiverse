"""Replay the Cartesian inputs of tdhf.cpp through the public Python API."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def reference(numbers, xyz, basis):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    for key, column in zip("xyz", zip(*xyz)):
        atoms.insert(key, np.array(column, dtype=np.float64))
    frame["atoms"] = atoms
    rhf = av.RHF(basis, tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-13
    with np.testing.assert_raises_regex(RuntimeError, "no SCF result"):
        av.TDHF(rhf).run(1)
    rhf.run(frame)
    if not rhf.converged():
        raise RuntimeError("RHF failed")
    return rhf


def replay(geom, basis, numbers, xyz, n, k, prefix=False):
    rhf = reference(numbers, xyz, basis)
    solver = av.TDHF(rhf)
    for channel in av.ExcitationChannel:
        if prefix:
            # Separate run so check.py sees exactly the C++ diagnostic sequence.
            energies = solver.run(3, channel).energy_ev
            pin = Path(__file__).with_name(f"{geom}-{channel.name}-{n}.json")
            expected = json.loads(pin.read_text())["excitation_ev"][:3]
            np.testing.assert_allclose(energies, expected, atol=1e-4, rtol=0)
            np.testing.assert_allclose(
                energies, solver.run(k, channel).energy_ev[:3], atol=1e-9, rtol=0
            )
            print(geom, channel.name, *energies)
            continue

        for count in (-1, 0, n + 1):
            with np.testing.assert_raises_regex(ValueError, "n_states"):
                solver.run(count, channel)
        if geom != "water3":
            first = solver.run(1, channel)
            full = solver.run(n, channel)
            assert full.energy_ev.shape == (n,) and first.energy_ev.shape == (1,)
            np.testing.assert_allclose(
                first.energy_ev, full.energy_ev[:1], atol=1e-9, rtol=0
            )
        result = solver.run(k, channel)
        assert result.channel == channel and not result.tda and not result.alda
        if geom != "water3":
            np.testing.assert_allclose(
                result.energy_ev, full.energy_ev[:k], atol=1e-9, rtol=0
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
