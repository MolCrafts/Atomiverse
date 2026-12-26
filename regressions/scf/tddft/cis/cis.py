"""Replay the Cartesian inputs of cis.cpp through the public Python API."""

import atomiverse as av
import molpy
import numpy as np


def replay(geom, basis, numbers, xyz, n, k):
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
    rhf.run(frame)
    if not rhf.converged():
        raise RuntimeError(f"RHF failed for {geom}")
    solver = av.TDA(rhf)
    for channel in av.ExcitationChannel:
        for count in (-1, 0, n + 1):
            with np.testing.assert_raises(ValueError):
                solver.run(count, channel)
        full = solver.run(n, channel)
        first = solver.run(1, channel)
        result = solver.run(k, channel)
        assert full.energy_ev.shape == (n,) and first.energy_ev.shape == (1,)
        assert result.channel == channel and result.tda and not result.alda
        np.testing.assert_allclose(
            first.energy_ev, full.energy_ev[:1], atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(
            result.energy_ev, full.energy_ev[:k], atol=1e-9, rtol=0
        )
        for energy, strength, moment in zip(
            result.energy_ev,
            result.oscillator_strength,
            result.transition_dipole_au,
            strict=True,
        ):
            print("CIS", geom, channel.name, rhf.energy(), energy, strength, *moment)


if __name__ == "__main__":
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
        5,
    )
    h = 0.629118
    replay(
        "ch4",
        "STO-3G",
        [6, 1, 1, 1, 1],
        [(0, 0, 0), (h, h, h), (-h, -h, h), (h, -h, -h), (-h, h, -h)],
        20,
        20,
    )
