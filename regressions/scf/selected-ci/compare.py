"""Compare check.cpp stdout with the archived PySCF spin products."""

import json
import sys
from pathlib import Path

import numpy as np


def _relative_sign(left, right):
    projection = np.vdot(left, right)
    if not np.isfinite(projection) or projection == 0:
        raise ValueError("CI coefficient overlap must be finite and nonzero")
    return 1 if projection > 0 else -1


def compare(line, ref, orbitals, result=None):
    data = np.fromstring(line[4:], sep=" ")
    energy, residual, cycles, matvecs = data[:4]
    na, nb = map(int, data[4:6])
    n = len(orbitals["mo"])
    a, b, vector, mo, overlap, h, g = np.split(
        data[6:],
        [na, na + nb, -3 * n * n - n**4, -2 * n * n - n**4, -n * n - n**4, -(n**4)],
    )
    if result is not None:
        # Use native MO diagnostics only for the same physical state.
        alpha, beta = result.alpha, result.beta
        np.testing.assert_array_equal(alpha, a)
        np.testing.assert_array_equal(beta, b)
        amplitudes = result.coefficients.ravel()
        phase = _relative_sign(amplitudes, vector)
        np.testing.assert_allclose(amplitudes * phase, vector, atol=1e-6, rtol=0)
        np.testing.assert_allclose(result.e_tot, energy, atol=1e-12, rtol=0)
        energy, residual = result.e_tot, result.residual
        cycles, matvecs = result.macrocycles, result.matvecs
        a, b, vector = alpha, beta, amplitudes
    for strings, expected, count in zip((a, b), ref["strings"], orbitals["sector"]):
        np.testing.assert_array_equal(strings, expected)
        if any(int(s).bit_count() != count for s in strings):
            raise ValueError("wrong spin sector")
    # Match orbital phases by the diagonal of the cross overlap.
    cross = np.array(orbitals["mo"]).T @ overlap.reshape(n, n) @ mo.reshape(n, n)
    signs = np.sign(cross.diagonal())
    pair = np.outer(signs, signs)
    np.testing.assert_allclose(cross * signs, np.eye(n), atol=1e-6, rtol=0)
    np.testing.assert_allclose(h.reshape(n, n) * pair, orbitals["h"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(
        g.reshape((n,) * 4) * np.multiply.outer(pair, pair),
        orbitals["g"],
        atol=1e-6,
        rtol=0,
    )

    def phases(strings):
        return [
            np.prod([signs[i] for i in range(n) if int(s) >> i & 1]) for s in strings
        ]

    aligned = vector.reshape(na, nb) * np.outer(phases(a), phases(b))
    expected = np.array(ref["coefficients"])
    aligned *= _relative_sign(aligned, expected)
    np.testing.assert_allclose(np.linalg.norm(aligned), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(aligned, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(energy, ref["total"], atol=1e-8, rtol=0)
    if not (energy >= orbitals["fci"] - 1e-8 and 0 <= residual <= 1e-6):
        raise ValueError("variational bound or residual failed")
    if ref["exhaustive"]:
        np.testing.assert_allclose(energy, orbitals["fci"], atol=1e-8, rtol=0)
    print(
        ref["case"],
        ref["select"],
        na,
        nb,
        int(cycles),
        int(matvecs),
        abs(energy - ref["total"]),
        residual,
        np.max(abs(aligned - expected)),
    )


if __name__ == "__main__":
    records = [
        json.loads(line)
        for line in Path(__file__).with_name("pyscf.jsonl").read_text().splitlines()
    ]
    orbitals = {r["case"]: r for r in records if "mo" in r}
    results = (line for line in sys.stdin if line.startswith("SCI "))
    for line, reference in zip(
        results, (r for r in records if "total" in r), strict=True
    ):
        compare(line, reference, orbitals[reference["case"]])
