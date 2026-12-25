"""Compare public CIS output on stdin with the archived PySCF spectra."""

import json
import sys
from pathlib import Path

import numpy as np


def check(geom, channel, rows, cpu=None):
    n, k = (208, 5) if geom == "ch2o-tda" else (20, 20)
    pin = json.loads(Path(__file__).with_name(f"{geom}-{channel}-{n}.json").read_text())
    if (
        pin["geom"] != geom
        or pin["channel"] != channel
        or not pin["converged"]
        or pin["td_converged"] != [True] * n
    ):
        raise ValueError("Invalid reference")
    ref = np.array(pin["excitation_ev"])
    if (
        ref.shape != (n,)
        or not np.isfinite(ref).all()
        or ref[0] <= 0
        or np.any(np.diff(ref) < 0)
        or (k < n and ref[k] - ref[k - 1] <= 1e-6)
    ):
        raise ValueError("Invalid spectrum or incomplete multiplet")
    if rows.shape != (k, 6) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid {geom} {channel} output")
    hf, energy, strength = rows[:, :3].T
    mu = rows[:, 3:]
    if np.any(np.diff(energy) < 0) or np.any(energy <= 0) or np.any(strength < 0):
        raise ValueError("Invalid CIS energies or strengths")
    np.testing.assert_allclose(hf, pin["e_tot_ha"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(energy, ref[:k], atol=1e-4, rtol=0)
    # Within a multiplet strengths may redistribute, but each must still
    # correspond to the reported transition vector.
    expected = (2 / 3) * (energy / 27.211386245988) * np.sum(mu**2, axis=1)
    np.testing.assert_allclose(strength, expected, atol=1e-3, rtol=0)
    if channel == "triplet":
        np.testing.assert_array_equal(rows[:, 2:], 0)
    if geom == "ch2o-tda" and channel == "singlet":
        # Independent historical PySCF 2.14.0 cross-check.
        np.testing.assert_allclose(hf, -113.865575118441, atol=1e-6, rtol=0)
        old = np.array([0.171581500059, 0.365672890232, 0.378524177461])
        np.testing.assert_allclose(energy[:3], old * 27.211386245988, atol=1e-4, rtol=0)
        np.testing.assert_allclose(
            strength[:3], [0, 0.0013120301, 0.2165661719], atol=1e-3, rtol=0
        )
        if strength[0] >= 1e-3 or mu[2, 2] ** 2 < 0.99 * (mu[2] @ mu[2]):
            raise ValueError("Incorrect formaldehyde transition assignment")

    moments = np.array(pin["transition_dipole_au"])
    osc = np.array(pin["oscillator_strength"])
    if cpu is not None:
        np.testing.assert_allclose(rows[:, :2], cpu[:, :2], rtol=1e-9, atol=0)
        moments = cpu[:, 3:]
        osc = cpu[:, 2]
    boundaries = np.flatnonzero(np.diff(ref[:k]) > 1e-6) + 1
    errors = []
    for group in np.split(np.arange(k), boundaries):
        got, want = mu[group], moments[group]
        # The orthogonal Procrustes transform is a single sign for one root.
        u, _, vt = np.linalg.svd(want @ got.T)
        aligned = u @ vt @ got
        np.testing.assert_allclose(aligned, want, atol=1e-5, rtol=0)
        if len(group) > 1:
            np.testing.assert_allclose(got.T @ got, want.T @ want, atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            strength[group].sum(), osc[group].sum(), atol=1e-3, rtol=0
        )
        errors.append(
            (np.max(abs(aligned - want)), abs(strength[group].sum() - osc[group].sum()))
        )
    print(
        geom,
        channel,
        "CPU" if cpu is not None else f"PySCF {pin['pyscf']}",
        "roots",
        k,
        "max abs errors (Ha, eV, aligned au, group f)",
        *map(
            float,
            [
                max(abs(hf - (cpu[:, 0] if cpu is not None else pin["e_tot_ha"]))),
                max(abs(energy - (cpu[:, 1] if cpu is not None else ref[:k]))),
                *np.max(errors, axis=0),
            ],
        ),
    )


def read_cases(stream):
    cases = {(g, c): [] for g in ("ch2o-tda", "ch4") for c in ("singlet", "triplet")}
    for line in stream:
        if line.startswith("CIS "):
            _, geom, channel, *values = line.split()
            cases[geom, channel].append(list(map(float, values)))
    return {key: np.array(rows) for key, rows in cases.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, help="also compare with this CPU output")
    args = parser.parse_args()
    if args.cpu:
        with args.cpu.open() as stream:
            reference = read_cases(stream)
    for key, rows in read_cases(sys.stdin).items():
        check(*key, rows)
        if args.cpu:
            check(*key, reference[key])
            check(*key, rows, reference[key])
