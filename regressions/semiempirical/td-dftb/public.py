"""Replay the two DFTB+ decks from pin_td_dftb.py JSON lines on stdin."""

import json
import math
from pathlib import Path
import sys

import atomiverse as av
import molpy
import numpy as np

HA_EV = 27.211386245988
DECKS = Path(__file__).resolve().parents[3] / "tools/tb_oracle/inputs/dftbplus"


def molecule(z, xyz, length=20.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(xyz, dtype=float).T):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.where(np.array(z) == 1, 1.008, 15.999))
    atoms.insert("atomic_number", np.array(z, np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(length)
    return frame


def check_structural(method, frame, result):
    bare = method.td_casida(frame, result.n_pair, result.channel, coupling_scale=0)
    np.testing.assert_allclose(bare.energy_ev, bare.ks_gap_ev, atol=1e-10, rtol=0)
    q = np.reshape(result.transition_charge, (result.n_pair, result.n_atoms))
    np.testing.assert_allclose(q.sum(axis=1), 0, atol=1e-10, rtol=0)
    omega = np.reshape(result.casida_ev2, (result.n_pair, result.n_pair))
    np.testing.assert_allclose(omega, omega.T, atol=1e-12, rtol=0)


def check_analytic(method):
    h2 = molecule([1, 1], [[0, 0, 0], [0.74, 0, 0]])
    s = method.td_casida(h2, 1)
    t = method.td_casida(h2, 1, av.TdDftbChannel.triplet)
    check_structural(method, h2, s)
    gap = s.ks_gap_ev[0]
    q = s.transition_charge[0]
    assert abs(q) > 0.5 and t.energy_ev[0] < gap < s.energy_ev[0]
    assert s.oscillator_strength[0] >= 0 and abs(t.oscillator_strength[0]) <= 1e-12
    r = 0.74 * 1.8897261245650618
    x = 3.2 * 0.4195 * r
    gamma = (1 - math.exp(-x) * (1 + 11 * x / 16 + 3 * x * x / 16 + x**3 / 48)) / r
    for state, interaction in [(s, 0.4195 - gamma), (t, -0.072)]:
        expected = math.sqrt(gap * (gap + 8 * q * q * interaction * HA_EV))
        np.testing.assert_allclose(state.energy_ev[0], expected, atol=1e-6, rtol=0)
    half = [
        method.td_casida(h2, 1, state.channel, coupling_scale=0.5).energy_ev[0]
        for state in (s, t)
    ]
    np.testing.assert_allclose(
        [gap, *half], [15.44081455, 16.39162450, 13.67637744], atol=1e-6, rtol=0
    )
    stretched = molecule([1, 1], [[0, 0, 0], [1.2, 0, 0]])
    assert method.td_casida(stretched, 1).energy_ev[0] < s.energy_ev[0]
    water = molecule([8, 1, 1], [[0, 0, 0], [1.05, 0, 0], [-0.26, 1, 0]])
    check_structural(method, water, method.td_casida(water, 4))


if __name__ == "__main__":
    method = av.DFTB2(av.DftbSkSet.mio)
    method.boundary = av.DftbBoundary.cluster
    method.scc_tol = 1e-12
    method.max_scc = 120
    method.spin_w_ha = av.kDftbSpinConstantsPbeHa
    check_analytic(method)
    species = {"td_dftb_h4": [1] * 4, "td_dftb_h2o": [8, 1, 1]}
    lengths = (20.0, 4.0, 6.0)
    required = {
        (deck, spin, length)
        for deck in species
        for spin in ("singlet", "triplet")
        for length in lengths
    }
    for pin in map(json.loads, sys.stdin):
        deck, spin = pin["deck"], pin["channel"]
        assert "DFTB+ release 26.1" in pin["version"]
        channel = getattr(av.TdDftbChannel, spin)
        xyz = np.loadtxt(DECKS / deck / "geo.gen", skiprows=2)[:, 2:]
        for length in lengths:
            required.remove((deck, spin, length))
            frame = molecule(species[deck], xyz, length)
            method.run(frame)
            assert method.last_scc_residual() <= method.scc_tol
            energy = float(frame.meta["energy"])
            if deck == "td_dftb_h2o":
                np.testing.assert_allclose(energy, -110.9590, atol=0.05, rtol=0)
            charges = -np.array(method.last_mulliken_dq())
            np.testing.assert_allclose(charges, pin["charges_e"], atol=1e-6, rtol=0)
            result = method.td_casida(frame, 2, channel)
            assert (
                len(result.energy_ev)
                == len(result.ks_gap_ev)
                == len(result.oscillator_strength)
                == 2
            )
            if deck == "td_dftb_h2o":
                full = method.td_casida(frame, result.n_pair, channel)
                np.testing.assert_array_equal(result.casida_ev2, full.casida_ev2)
                np.testing.assert_allclose(
                    result.energy_ev, full.energy_ev[:2], atol=1e-11, rtol=0
                )
                np.testing.assert_allclose(
                    result.oscillator_strength,
                    full.oscillator_strength[:2],
                    atol=1e-11,
                    rtol=0,
                )
            eps = np.array(pin["eigenvalues_ha"])
            gaps = eps[result.pair_virt] - eps[result.pair_occ]
            expected_gaps = np.sort(gaps * HA_EV)[:2]
            np.testing.assert_allclose(
                result.ks_gap_ev, expected_gaps, atol=1e-4, rtol=0
            )
            check_structural(method, frame, result)
            np.testing.assert_allclose(
                result.energy_ev, pin["energy_ev"], atol=1e-4, rtol=0
            )
            np.testing.assert_allclose(
                result.oscillator_strength,
                pin["oscillator_strength"],
                atol=1e-6,
                rtol=0,
            )
            # Half scale reproduces the former factor-two response.
            old = method.td_casida(frame, 2, channel, coupling_scale=0.5)
            delta = np.abs(np.array(old.energy_ev) - pin["energy_ev"])
            assert np.max(delta) > 1e-4
            print(
                json.dumps(
                    dict(
                        version=pin["version"],
                        deck=deck,
                        spin=spin,
                        box_angstrom=length,
                        ground_energy_ev=energy,
                        charges_e=charges.tolist(),
                        charge_error_e=np.abs(charges - pin["charges_e"]).tolist(),
                        gaps_ev=result.ks_gap_ev,
                        gap_error_ev=np.abs(result.ks_gap_ev - expected_gaps).tolist(),
                        strengths=result.oscillator_strength,
                        strength_error=np.abs(
                            np.array(result.oscillator_strength)
                            - pin["oscillator_strength"]
                        ).tolist(),
                        energy_ev=result.energy_ev,
                        error_ev=np.abs(
                            np.array(result.energy_ev) - pin["energy_ev"]
                        ).tolist(),
                        control_error_ev=delta.tolist(),
                    )
                ),
                flush=True,
            )
    if required:
        raise ValueError(f"Missing cases {required}")
