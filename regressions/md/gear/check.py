"""Check archived snapshot measurements and identities on public Gear output."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[2] / "tools/lammps_oracle/inputs/gear"
CONFIG = {"config", "free", "hot", "negative"}
GAUSS = {
    f"{kind}{axis}" for kind in ("kinetic", "flow", "transverse") for axis in range(3)
} | {"eight"}
CASES = CONFIG | GAUSS | {"field", "born"}
CHECKPOINTS = (0, 1, 2, 3, 4, 5, 6, 40)
CANCELLATION = ("negative", 9, "predicted")
H = 0.001
# Integrals of the Lagrange basis polynomials, newest sample first.
AB = np.array([1901, -2774, 2616, -1274, 251]) / 720
AM = np.array([475, 1427, -798, 482, -173, 27]) / 1440


def records(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        key = row["case"], row["step"], row["phase"]
        if key in rows:
            raise ValueError(f"duplicate {key}")
        rows[key] = row
    return rows


def trace(r):
    total = 0
    for i in range(len(r)):
        for j in range(i):
            d = np.linalg.norm(r[i] - r[j])
            a, rho, c, b = [
                (2, 0.35, 0.12, 0.01),
                (2.2, 0.34, 0.15, 0.012),
                (1.8, 0.36, 0.1, 0.009),
            ][i % 2 + j % 2]
            total += 2 * (
                a * np.exp((1 - d) / rho) * (1 / rho**2 - 2 / (rho * d))
                - 30 * c / d**8
                + 56 * b / d**10
            )
    return total


def peculiar(v, m, name):
    w = v - np.average(v, axis=0, weights=m[:, 0])
    dof = 3 * len(v) - 3
    if name.startswith("transverse"):
        w[:, int(name[-1])] = 0
        dof = 2 * len(v) - 2
    elif name.startswith("flow") or name == "eight":
        axis = 1 if name == "eight" else int(name[-1])
        species = 8 if name == "eight" else 2
        for i in range(species):
            group = slice(i, None, species)
            w[group, axis] = v[group, axis] - np.average(
                v[group, axis], weights=m[group, 0]
            )
        dof = 3 * len(v) - 2 - species
    return w, np.sum(m * w * w) / (dof * 0.04)


def trajectory(name, rows, pins, check):
    n = 8 if name == "eight" else 4
    m = (1 + np.arange(n) % 2)[:, None]
    drive = np.where(m == 1, 0.8, -0.7) * [0.17, -0.13, 0.09]
    if name == "free":
        drive *= 0
    history = []
    for step in range(41):
        key = name, step, "predicted" if step else "corrected"
        row = rows[key]
        atoms = np.array(row["atoms"])
        r, v, force = np.split(atoms, 3, axis=1)
        if not step:
            if name in GAUSS:
                w, ratio = peculiar(v, m, name)
                v = v + w * (ratio**-0.5 - 1)
            start_r, start_v = r, v
            previous = np.r_[r.ravel(), v.ravel(), 0.0]
            pred = previous
        else:
            pred = previous + H * (AB @ history[:5])
        rp, vp = pred[:-1].reshape(2, n, 3)
        if step:
            observed = np.asarray(row["predictor"])
            if observed.shape != (n, 6):
                raise ValueError(f"{key}: invalid predictor dimensions")
            check("predicted position", observed[:, :3], rp)
            check("predicted velocity", observed[:, 3:], vp)
            rp, vp = np.split(observed, 2, axis=1)
        if step and (step in CHECKPOINTS or key == CANCELLATION):
            yield key, rp
        if step in CHECKPOINTS:
            yield (name, step, "corrected"), r
        pin = pins.get(key)
        if pin:
            force = np.array(pin["force"]).reshape(n, 3)
        acc = force / m
        dx = vp.copy()
        rate = 0.0
        if name in GAUSS:
            w, _ = peculiar(vp, m, name)
            alpha = np.sum(m * w * acc) / np.sum(m * w * w)
            acc -= alpha * w
            if step:
                check("alpha", row["alpha"], alpha)
                check(
                    "orthogonality",
                    np.sum(m * w * (force / m - row["alpha"] * w)),
                    0.0,
                    1e-12,
                )
        if name in CONFIG:
            internal = force - drive
            if pin and name != "free":
                internal = np.array(pin["internal"]).reshape(n, 3)
            lap = trace(rp)
            norm = np.sum(internal**2)
            rate = (norm - (4 if name == "hot" else 0.04) * lap) / 20
            dx += pred[-1] * internal
            if step:
                check("temperature", row["temperature"], norm / lap)
            elif (lap < 0) != (name == "negative") or (rate < 0) != (name == "hot"):
                raise ValueError(f"unexpected startup sign in {name}: {lap}, {rate}")
        rhs = np.r_[dx.ravel(), acc.ravel(), rate]
        if not step:
            slope = np.zeros_like(rhs)
            slope[: 3 * n] = (acc + rate * (force - drive)).ravel()
            history = [rhs - j * H * slope for j in range(5)]
            continue
        history = [rhs, *history[:5]]
        corrected = previous + H * (AM @ history)
        rc, vc = corrected[:-1].reshape(2, n, 3)
        if name in GAUSS:
            w, ratio = peculiar(vc, m, name)
            check("drift", row["drift"], abs(ratio - 1), 1e-12)
            wc, after = peculiar(v, m, name)
            check("constraint", after, 1.0, 1e-12)
            check("excluded", v - wc, vc - w, 1e-12)
            vc += w * (ratio**-0.5 - 1)
        if name == "field":
            t = step * H
            check(
                "ballistic r",
                r - start_r - start_v * t - drive / m * t * t / 2,
                0.0,
                1e-12,
            )
            check("ballistic v", v, start_v + drive / m * t, 1e-12)
        check("position", r - rc, 0.0)
        check("velocity", v, vc)
        check("xi", row["xi"], corrected[-1])
        previous = np.r_[r.ravel(), v.ravel(), row["xi"]]


def observables(row):
    atoms = np.asarray(row["atoms"])
    expected = 8 if row["case"] == "eight" else 4
    if (
        atoms.shape != (expected, 9)
        or not np.isfinite(atoms).all()
        or len(row["virial"]) != 6
    ):
        raise ValueError("invalid atoms or virial length")
    return np.r_[row["energy"], atoms[:, 6:].ravel(), row["virial"]]


def diagnostics(row):
    return np.array([row[k] for k in ("alpha", "drift", "xi", "temperature")])


def verify(path, twin=None):
    rows = records(path)
    pins = records(HERE / "lammps.jsonl")
    snapshots = records(INPUT / "snapshots.jsonl")
    expected = {(c, i, "predicted") for c in CASES for i in range(1, 41)}
    expected.update((c, i, "corrected") for c in CASES for i in CHECKPOINTS)
    expected.update((c, 40, "single") for c in CASES)
    pinned = {k for k in expected if k[1] in CHECKPOINTS and k[2] != "single"}
    pinned.add(CANCELLATION)
    if rows.keys() != expected or snapshots.keys() != pinned or pins.keys() != pinned:
        raise ValueError("unexpected case, step or phase coverage")
    cpu = records(twin) if twin else {}
    if twin and cpu.keys() != expected:
        raise ValueError("incomplete CPU twin")
    worst = {}

    def check(label, actual, reference, tol=1e-10, relative=False):
        a, b = np.asarray(actual), np.asarray(reference)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"{name} {label}: nonfinite value")
        scale = np.where(b == 0, 1, abs(b)) if relative else 1
        error = np.abs(a - b) / scale
        limit = np.where(b == 0, 1e-12, tol) if relative else tol
        if np.any(error > limit):
            raise ValueError(f"{name} {label}: max error {error.max()} exceeds bound")
        worst[label] = max(worst.get(label, 0.0), float(error.max()))

    for name in sorted(CASES):
        for key, positions in trajectory(name, rows, pins, check):
            replay = np.array(snapshots[key]["positions"])
            if replay.shape != positions.shape:
                raise ValueError(f"{key}: invalid replay dimensions")
            if snapshots[key].get("crossed"):
                replay[0, 0] += 9
            check("coordinates", positions, replay)
        for key in sorted(expected):
            if key[0] != name:
                continue
            row = rows[key]
            val = observables(row)
            diag = diagnostics(row)
            if not (np.isfinite(val).all() and np.isfinite(diag).all()):
                raise ValueError(f"{key}: nonfinite result")
            if key in pins:
                pin = pins[key]
                if (
                    pin["version"] != 20250722
                    or len(pin["force"]) != val.size - 7
                    or len(pin["virial"]) != 6
                ):
                    raise ValueError(f"{key}: invalid pin")
                check(
                    "LAMMPS " + key[2],
                    val,
                    np.r_[pin["energy"], pin["force"], pin["virial"]],
                    1e-8,
                    True,
                )
            if key[1]:
                md = rows[name, key[1], "predicted"]
                check(
                    "retrieval",
                    np.asarray(row["atoms"])[:, :6],
                    np.asarray(md["atoms"])[:, :6],
                    1e-9,
                    True,
                )
                if key[2] == "single":
                    check("continuation", val, observables(md), 1e-9, True)
                    check("continuation diagnostics", diag, diagnostics(md))
                    predictor = np.asarray(row["predictor"])
                    if predictor.shape != np.shape(md["predictor"]):
                        raise ValueError(f"{key}: invalid predictor dimensions")
                    check(
                        "continuation predictor", predictor, md["predictor"], 1e-9, True
                    )
            if twin:
                check("CPU observables", val, observables(cpu[key]), 1e-9, True)
                check(
                    "CPU trajectory",
                    np.array(row["atoms"])[:, :6],
                    np.array(cpu[key]["atoms"])[:, :6],
                    1e-9,
                    True,
                )
                if key[2] in ("predicted", "single"):
                    check(
                        "CPU predictor",
                        row["predictor"],
                        cpu[key]["predictor"],
                        1e-9,
                        True,
                    )
                check("CPU diagnostics", diag, diagnostics(cpu[key]))
    print(json.dumps({"records": len(rows), "pins": len(pins), "max_errors": worst}))


if __name__ == "__main__":
    verify(*sys.argv[1:])
