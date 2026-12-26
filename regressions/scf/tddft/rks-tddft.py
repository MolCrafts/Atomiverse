"""Replay restricted full-response pins through the public Python API."""

import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse import ExcitationChannel, RKS, TDDFT

HA_EV = 27.211386245988
TDA_EV = {"pbe": 26.210883282417658, "b3lyp": 25.928364822972}


def frame_for(pin):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    for name, values in zip("xyz", np.array(pin["xyz_angstrom"]).T):
        atoms.insert(name, values.copy())
    atoms.insert("atomic_number", np.array(pin["atomic_numbers"], dtype=np.uint32))
    frame["atoms"] = atoms
    return frame


def replay(pin):
    n = pin["nstates"]
    mf = RKS(pin["basis"].upper(), pin["xc"].upper(), tol=pin["conv_tol"])
    mf.grid = "MatchPySCF"
    mf.run(frame_for(pin))
    assert mf.converged() and abs(mf.energy() - pin["e_tot_ha"]) < 1e-4
    channel = ExcitationChannel[pin["channel"]]
    result = TDDFT(mf).run(n, channel)
    assert result.channel == channel and not result.tda and not result.alda
    e, f, mu = result.energy_ev, result.oscillator_strength, result.transition_dipole_au
    assert e.shape == f.shape == (n,) and mu.shape == (n, 3)
    assert (e > 0).all() and (np.diff(e) >= 0).all()
    ref = np.array(pin["excitation_ev"])
    max_error_ev = np.max(abs(e - ref))
    assert max_error_ev < 1e-4, (e, ref)
    assert np.max(abs(e / HA_EV - pin["excitation_ha"])) < 1e-4 / HA_EV
    np.testing.assert_allclose(f, 2 * e * (mu**2).sum(axis=1) / (3 * HA_EV), atol=1e-12, rtol=0)
    dipoles = np.array(pin["transition_dipole_au"])
    strengths = np.array(pin["oscillator_strength"])
    if channel == ExcitationChannel.triplet:
        assert not mu.any() and not f.any()
    elif pin["geom"] == "h2":
        assert abs(e[0] - TDA_EV[pin["xc"]]) >= 0.05
        assert np.max(abs(mu[0, :2])) < 1e-10
        assert abs(abs(mu[0, 2]) - abs(dipoles[0, 2])) < 1e-4
    # Rotations within a degenerate manifold preserve its Cartesian Gram matrix.
    for group in np.split(np.arange(n), np.flatnonzero(np.diff(ref) > 1e-7) + 1):
        assert abs(f[group].sum() - strengths[group].sum()) < 0.15
        a, b = mu[group], dipoles[group]
        assert np.max(abs(a.T @ a - b.T @ b)) < 1e-4
    print(json.dumps(dict(geom=pin["geom"], xc=pin["xc"], channel=pin["channel"],
                          pyscf=pin["pyscf"], max_error_ev=max_error_ev,
                          energy_ev=e.tolist(), oscillator_strength=f.tolist(),
                          transition_dipole_au=mu.tolist(), energy_ha=mf.energy())))


if __name__ == "__main__":
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines():
        replay(json.loads(line))
