"""Replay the two-atom OpenMM Reference deck and independent harmonic cases."""

import json
import numpy as np
from atomiverse import BondHarmonic
from atomiverse.path import Rpmd
from check_rpmd import check, frame, read, root

d = json.loads((root / "contraction.json").read_text())


def run(q, m, groups, factor, zero=False):
    ring = Rpmd(
        len(q), d["omega_per_bead_ps"] / (2 * np.pi), d["dt_ps"] / factor, units="lj"
    )
    for group in groups:
        g = d[("fast", "slow")[group]]
        bond = BondHarmonic([g["K"]], [0.0 if zero else g["r0"]])
        if group:
            ring.set_slow_evaluator(bond, m)
        else:
            ring.set_evaluator(bond)
    beads = [frame(x, d["v"], d["mass"]) for x in q]
    ring.initialize(beads)
    return ring, beads[0].copy()


def forces(ring, f, expected, energy):
    ring.run(f, 0)
    actual = np.array([read(ring.bead(i), "f") for i in range(len(expected))])
    for x, y in (
        (actual, expected),
        (read(f, "f"), expected.mean(axis=0)),
        (ring.potential, energy),
    ):
        check(x, y)
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
    return float(np.max(abs(actual - expected)))


def analytic(p, m, groups):
    phase = 2 * np.pi * np.arange(p)[:, None, None] / p
    q = np.tile(d["q"], (p, 1, 1))
    low = q.copy()
    for k in range(1, p // 2 + 1):
        mode = (np.cos(k * phase) * d["cos"] + np.sin(k * phase) * d["sin"]) / k
        q += mode
        if k <= m // 2:
            low += mode
    expected = np.zeros_like(q)
    energy = 0.0
    for group in groups:
        x = low if group else q
        delta = x[:, 0] - x[:, 1]
        K = d[("fast", "slow")[group]]["K"]
        expected[:, 0] -= 2 * K * delta
        energy += K * np.sum(delta**2)
    expected[:, 1] = -expected[:, 0]
    ring, f = run(q, m, groups, 1, True)
    error = forces(ring, f, expected, energy)
    if m < p and groups == [1]:
        for wrong in (expected * m / p, -2 * K * (q - q[:, ::-1])):
            assert np.max(abs(wrong - expected)) > 1e-10
    return error


def replay(records):
    first = records[0]
    p, m, groups = (first[k] for k in ("P", "M", "groups"))
    expected = np.zeros((p, 2, 3))
    energy = 0.0
    states, drifts, errors = [], [], []
    for r in records:
        if "group" in r:
            a = r["copy"]
            if r["group"]:
                spectrum = np.zeros((m, 2, 3))
                spectrum[a] = r["f"]
                coeff = np.fft.fft(spectrum, axis=0) / m
                phase = 2j * np.pi * np.outer(np.arange(p) / p, np.fft.fftfreq(m) * m)
                expected += np.einsum("ij,jkl->ikl", np.exp(phase), coeff).real
                energy += p / m * r["potential"]
            else:
                expected[a] += r["f"]
                energy += r["potential"]
            continue
        factor = r["factor"]
        if not r["step"]:
            q = r["q"]
            ring, f = run(q, m, groups, factor)
            errors.append(forces(ring, f, expected, energy))
            initial = ring.total_energy
            states.append([])
            drifts.append(0.0)
        ring.run(f, r["step"] * factor - ring.steps)
        drifts[-1] = max(drifts[-1], abs(ring.total_energy - initial))
        copies = [ring.bead(i) for i in range(p)]
        state = []
        for name, key in (("q", ""), ("v", "v")):
            value = np.array([read(b, key) for b in copies])
            errors.append(check(value, r[name]))
            state.append(value)
        states[-1].append(state)
    for x in (*np.moveaxis(np.array(states), 2, 0),):
        a, b = np.max(abs(np.diff(x, axis=0)).reshape(2, -1), axis=1)
        assert 3.8 <= a / b <= 4.2
        assert np.max(abs(x[0] - x[2])) <= 4 * a / 3 + 1e-9 * np.max(abs(x))
    for a, b in zip(drifts, drifts[1:]):
        assert 3.8 <= a / b <= 4.2
    print(
        json.dumps(dict(P=p, M=m, groups=groups, max_error=max(errors), drift=drifts))
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "analytic_max_abs": max(
                    analytic(p, m, g)
                    for p, m in d["rings"] + [[7, 7]]
                    for g in ([1], [0, 1])
                )
            }
        )
    )
    cases = {}
    for line in (root / "contraction.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert r["version"] == "8.6.1" and r["platform"] == "Reference"
        cases.setdefault((r["P"], r["M"], tuple(r["groups"])), []).append(r)
    for records in cases.values():
        replay(records)
