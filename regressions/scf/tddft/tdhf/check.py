"""Compare public TDHF output on stdin with the archived PySCF spectra."""

import json
import sys
from pathlib import Path

import numpy as np


def check_residuals(data):
    if not np.isfinite(data).all() or np.any(abs(data[0] - 1) > 1e-10):
        raise ValueError("Invalid TDHF metric")
    if np.any(data[1:] < 0) or np.any(data[1:] >= 1e-9):
        raise ValueError("TDHF residual exceeds tolerance")
    np.testing.assert_allclose(
        data[3], np.hypot(data[1], data[2]) / np.sqrt(2), rtol=1e-12
    )


def check(geom, channel, rows, cpu=None):
    n, k = {
        "ch2o-tda": (208, 8),
        "ch4": (20, 20),
        "water3": (630, 1),
        "znh2": (3, 3),
    }[geom]
    pin = json.loads(Path(__file__).with_name(f"{geom}-{channel}-{n}.json").read_text())
    if (
        pin["geom"] != geom
        or pin["channel"] != channel
        or pin["method"] != "tdhf"
        or pin["nstates"] != n
        or not pin["cart"]
        or not pin["converged"]
        or pin["td_converged"] != [True] * n
    ):
        raise ValueError("Invalid reference")
    diagnostics = np.asarray(
        [
            pin[key]
            for key in (
                "metric",
                "residual_plus_ha",
                "residual_minus_ha",
                "residual_ha",
                "scaled_residual_ha",
            )
        ]
    )
    if diagnostics.shape != (5, n):
        raise ValueError("Incomplete PySCF residuals")
    check_residuals(diagnostics)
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
        raise ValueError("Invalid TDHF energies or strengths")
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
        old = np.array([0.165369739863, 0.356745006619, 0.358521315202])
        np.testing.assert_allclose(energy[:3], old * 27.211386245988, atol=1e-4, rtol=0)
        np.testing.assert_allclose(
            strength[:3], [0, 0.0008026642, 0.1795988961], atol=1e-3, rtol=0
        )
        if strength[0] >= 1e-3 or mu[2, 2] ** 2 < 0.99 * (mu[2] @ mu[2]):
            raise ValueError("Incorrect formaldehyde transition assignment")

    moments = np.array(pin["transition_dipole_au"])
    oracle_moments = moments
    osc = np.array(pin["oscillator_strength"])
    if cpu is not None:
        np.testing.assert_allclose(rows[:, :2], cpu[:, :2], rtol=1e-9, atol=0)
        moments = cpu[:, 3:]
        osc = cpu[:, 2]
    boundaries = np.flatnonzero(np.diff(ref[:k]) > 1e-6) + 1
    errors = []
    relative = [(0.0, 0.0, 0.0)]  # No bright groups in a triplet spectrum.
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
        if np.linalg.norm(oracle_moments[group]) >= 1e-10:
            gram = want.T @ want
            if np.linalg.norm(gram) == 0 or osc[group].sum() == 0:
                raise ValueError("Missing bright reference transition")
            relative.append(
                (
                    np.linalg.norm(aligned - want) / np.linalg.norm(want),
                    np.linalg.norm(got.T @ got - gram) / np.linalg.norm(gram),
                    abs(strength[group].sum() / osc[group].sum() - 1),
                )
            )
        errors.append(
            (np.max(abs(aligned - want)), abs(strength[group].sum() - osc[group].sum()))
        )
    baseline = (
        cpu[:, :2]
        if cpu is not None
        else np.column_stack((np.full(k, pin["e_tot_ha"]), ref[:k]))
    )
    maxima = np.r_[
        np.max(abs(rows[:, :2] / baseline - 1), axis=0), np.max(relative, axis=0)
    ]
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
                max(abs(hf - baseline[:, 0])),
                max(abs(energy - baseline[:, 1])),
                *np.max(errors, axis=0),
            ],
        ),
        "max relative (Ha, eV, aligned, Gram, group f)",
        *map(float, maxima),
    )
    if cpu is not None:
        np.testing.assert_allclose(maxima, 0, atol=1e-9, rtol=0)


def read_cases(stream, zinc=False):
    cases = {
        (g, c): []
        for g in ("ch2o-tda", "ch4", "water3")
        for c in ("singlet", "triplet")
    }
    if zinc:
        cases["znh2", "singlet"] = []
    diagnostics = []
    tda = []
    for line in stream:
        if "TDHF residual " in line:
            channel, index, *values, unit = line.split("TDHF residual ")[1].split()
            if unit != "Ha" or [v.split("=")[0] for v in values] != [
                "metric",
                "plus",
                "minus",
                "full",
                "scaled",
            ]:
                raise ValueError("Unexpected TDHF diagnostic")
            diagnostics.append(
                (channel, index, [float(v.split("=")[1]) for v in values])
            )
        elif line.startswith("TDA first "):
            tda.append(float(line.split()[-1]))
        elif line.startswith("TDHF "):
            _, geom, channel, *values = line.split()
            cases[geom, channel].append(list(map(float, values)))
    expected = [
        (channel, f"{i}/{count}")
        for full, prefix in ((208, 8), (20, 20), (630, 1))
        for channel in ("singlet", "triplet")
        for count in ((prefix,) if full > 512 else (1, full, prefix))
        for i in range(1, count + 1)
    ]
    if zinc:
        expected.extend(("singlet", f"{i}/3") for i in range(1, 4))
    if [(ch, index) for ch, index, _ in diagnostics] != expected:
        raise ValueError("Missing or misordered TDHF diagnostics")
    data = np.array([row for _, _, row in diagnostics]).T
    check_residuals(data)
    print(
        "max metric error", max(abs(data[0] - 1)), "max residual (Ha)", data[1:].max()
    )
    np.testing.assert_allclose(
        tda, [0.171581500059 * 27.211386245988], atol=1e-4, rtol=0
    )
    return {key: np.array(rows) for key, rows in cases.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, help="also compare with this CPU output")
    parser.add_argument("--znh2", action="store_true", help="require ZnH2 on both inputs")
    args = parser.parse_args()
    if args.cpu:
        with args.cpu.open() as stream:
            reference = read_cases(stream, args.znh2)
    for key, rows in read_cases(sys.stdin, args.znh2 or args.cpu is not None).items():
        check(*key, rows)
        if args.cpu and key in reference:
            check(*key, reference[key])
            check(*key, rows, reference[key])
