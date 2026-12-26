"""Check public MD samples against the archived pins and free-particle draws."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

PINS = (
    Path(__file__).resolve().parents[3]
    / "regressions/md/respa-fixes/lammps-20250722.jsonl"
)
SCHEDULES = ([4], [2, 3])
RAMP = (0, 1, 2, 12)


def compare(record, ref, context, tolerance):
    if record["step"] != ref["step"]:
        raise ValueError((context, "unexpected step", record["step"]))
    worst = 0
    for key in ("x", "v", "f", "energy", "stress"):
        if key not in ref:
            continue
        actual, expected = np.asarray(record[key]), np.asarray(ref[key])
        if actual.shape != expected.shape or not np.all(np.isfinite(expected)):
            raise ValueError((context, key, "invalid reference or shape"))
        delta = abs(actual - expected)
        if not np.all(
            delta <= np.where(expected == 0, 1e-12, tolerance * abs(expected))
        ):
            raise ValueError((context, key, actual, expected))
        worst = max(worst, np.max(delta / np.where(expected == 0, 1, abs(expected))))
    return float(worst)


def noise_scale(steps):
    return np.sqrt(2 * (1 + steps / 6) / 0.004)


def moments(raw, name):
    # Pool seeds, tags and Cartesian components separately at each checkpoint.
    force, velocity = raw.transpose(3, 0, 2, 1, 4).reshape(2, 2, 4, -1)
    for schedule in raw:
        draws = schedule[:, :, 0].reshape(-1, 12288)
        if len(np.unique(draws, axis=0)) != len(draws):
            raise ValueError((name, "repeated force sample"))
    steps = np.array(RAMP)[:, None]
    noise = force + velocity - np.where(steps, 0.002 * force, 0)
    z = noise / noise_scale(steps)
    mean = z.mean(axis=-1)
    second = (z * z).mean(axis=-1)
    centered = (z - mean[..., None]) / z.std(axis=-1, keepdims=True)
    corr = (centered[:, :2] * centered[:, 1:3]).mean(axis=-1)
    bound = 5 / np.sqrt(z.shape[-1])
    for values, target, limit in (
        (mean, 0, bound),
        (second, 1, bound * np.sqrt(2)),
        (corr, 0, bound),
    ):
        if not np.all(abs(values - target) <= limit):
            raise ValueError((name, values, limit))
    print(
        json.dumps(
            {
                "engine": name,
                "mean": mean.tolist(),
                "second": second.tolist(),
                "correlation": corr.tolist(),
            }
        )
    )
    return np.stack((mean, second))


def ramp_sample(records, step):
    record = next(records)
    if record["step"] != step:
        raise ValueError(("unexpected ramp step", record["step"], step))
    for key in ("x", "v", "f"):
        if len(record[key]) != 12288 or not np.isfinite(record[key]).all():
            raise ValueError((step, key, "invalid ramp sample"))
    return record


def check_continuation(records, checkpoint, context):
    prefixes = [ramp_sample(records, step) for step in (3, 7, 12)]
    compare(prefixes[-1], checkpoint, context, 1e-9)
    for ref in prefixes:
        step = ref["step"]
        compare(ramp_sample(records, step), ref, (*context, step), 1e-9)


def check(path, pins, oracle, cpu=None):
    with path.open() as stream:
        records = iter(json.loads(line) for line in stream if line.startswith("{"))
        saved = []
        external = parity = 0
        for loops, drag, field in product(SCHEDULES, (False, True), (False, True)):
            for step in (0, 1, 3, 7, 12):
                context = (loops, drag, field, step)
                ref = pins[len(saved)]
                if context != tuple(ref[k] for k in ("loops", "drag", "field", "step")):
                    raise ValueError(("wrong pin", context))
                record = next(records)
                external = max(external, compare(record, ref, context, 1e-8))
                if cpu is not None:
                    parity = max(
                        parity, compare(record, cpu[len(saved)], context, 1e-9)
                    )
                saved.append(record)
            compare(next(records), record, context, 1e-9)
            for ref in saved[-3:]:
                compare(next(records), ref, context, 1e-9)
        print(
            json.dumps({"engine": path.name, "lammps_max": external, "cpu_max": parity})
        )
        raw = np.empty((2, 8, 4, 2, 12288))
        for i, seed in product(range(2), range(8)):
            for j, step in enumerate(RAMP):
                record = ramp_sample(records, step)
                raw[i, seed, j] = record["f"], record["v"]
            check_continuation(records, record, (i, seed))
        # The same free particles must receive the same kick regardless of
        # inner subdivisions. Remove drag at the pre-final-kick velocity.
        kicks = np.empty((2, 13, 12288))
        for i, schedule in enumerate(kicks):
            for step in range(len(schedule)):
                record = ramp_sample(records, step)
                force = np.asarray(record["f"])
                velocity = np.asarray(record["v"])
                if step in RAMP:
                    np.testing.assert_array_equal(
                        [force, velocity], raw[i, 0, RAMP.index(step)]
                    )
                schedule[step] = force + (
                    velocity - 0.002 * force if step else velocity
                )
            if len(np.unique(schedule, axis=0)) != len(schedule):
                raise ValueError((path.name, i, "repeated kick"))
            # A reused draw changes magnitude with temperature. Test all
            # step pairs, including those between the pooled checkpoints.
            draws = schedule / noise_scale(np.arange(len(schedule))[:, None])
            corr = np.corrcoef(draws)
            np.fill_diagonal(corr, 0)
            if not np.all(abs(corr) <= 5 / np.sqrt(draws.shape[1])):
                pair = np.unravel_index(abs(corr).argmax(), corr.shape)
                raise ValueError((path.name, i, "correlated draws", pair, corr[pair]))
        np.testing.assert_array_equal(kicks[0], kicks[1])
        print(json.dumps({"engine": path.name, "matching_kicks": len(kicks[0])}))
        if next(records, None) is not None:
            raise ValueError("extra samples")
    difference = moments(raw, path.name) - oracle
    if not np.all(
        abs(difference) <= 5 * np.sqrt(np.array([2, 4])[:, None, None] / 98304)
    ):
        raise ValueError(("engine differences", difference))
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ramps", type=Path)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("cuda", type=Path, nargs="?")
    args = parser.parse_args()
    pins = list(map(json.loads, PINS.read_text().splitlines()))
    if len(pins) != 40:
        raise ValueError("expected 40 LAMMPS pins")
    oracle = moments(np.load(args.ramps).reshape(2, 8, 4, 2, 12288), "LAMMPS")
    cpu = check(args.cpu, pins, oracle)
    if args.cuda:
        check(args.cuda, pins, oracle, cpu)
