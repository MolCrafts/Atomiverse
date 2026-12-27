"""Check public KMC event histories against pin.jsonl, including two controls."""

import json
import math
import sys
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def replay(pin, rates):
    edges = [(x, (x + i + 1) % 4, k) for x in range(4) for i, k in enumerate(rates)]
    events = pin["events_per_seed"]
    waits = np.empty((len(pin["seeds"]), events), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    wait_sums = [0.0] * len(rates)
    streams = []
    for seed, samples in zip(pin["seeds"], waits, strict=True):
        frame = molpy.Frame()
        frame.meta["units_style"] = "lj"
        frame.meta["kmc_state"] = 0
        atoms = molpy.Block()
        for axis in "xyz":
            atoms.insert(axis, np.zeros(1))
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        driver = av.KMC(seed=seed)
        driver.set_event(av.StateTransitions(edges))
        driver.set_solver(av.LinearKineticSolver())

        state, clock = 0, 0.0
        local = [0, 0, 0]
        for step in range(events):
            if driver.run(frame, n_events=1) != 1:
                raise RuntimeError(f"seed {seed}, event {step}: unexpected stop")
            meta = frame.meta
            source, channel = divmod(meta["kmc_event_id"], 3)
            wait = meta["kmc_waiting_time_ps"]
            time = meta["kmc_time_ps"]
            if (
                source != state
                or rates[channel] == 0
                or meta["kmc_state"] != (state + channel + 1) % 4
                or not math.isfinite(wait)
                or wait <= 0
                or not math.isfinite(time)
                or time <= clock
                or time != clock + wait
            ):
                raise ValueError(
                    f"seed {seed}, event {step}: invalid transition or clock"
                )
            state, clock = meta["kmc_state"], time
            local[channel] += 1
            wait_sums[channel] += wait
            samples[step] = wait
        counts += local
        streams.append(dict(seed=seed, counts=local, time_ps=clock, state=state))

    if len(set(waits[:, 0])) != len(streams):
        raise ValueError("seeds did not produce distinct first waits")
    waits = waits.ravel()
    errors = {}

    def check(name, value, target):
        errors[name] = float((value - target["value"]) / target["se"])

    mean = pin["mean_ps"]["value"]
    for i in (0, 2):
        check(f"channel_{i}", counts[i] / waits.size, pin["channels"][i])
        if counts[i] == 0:
            raise ValueError(f"no observations for positive channel {i}")
        check(
            f"mean_ps_channel_{i}",
            wait_sums[i] / counts[i],
            {"value": mean, "se": mean / math.sqrt(counts[i])},
        )
    check("mean_ps", waits.mean(), pin["mean_ps"])
    waits.partition([level["rank"] - 1 for level in pin["levels"]])
    for level in pin["levels"]:
        rank = level["rank"]
        survival = np.count_nonzero(waits > level["quantile_ps"]["value"]) / waits.size
        check(f"survival_{rank}", survival, level["survival"])
        check(f"quantile_{rank}", waits[rank - 1], level["quantile_ps"])

    failed = {key for key, z in errors.items() if not abs(z) <= pin["max_se"]}
    print(
        json.dumps(
            dict(
                rates_per_ps=rates,
                streams=streams,
                counts=counts.tolist(),
                errors_se=errors,
                failed=sorted(failed),
            )
        ),
        flush=True,
    )
    return failed


if __name__ == "__main__":
    reference = json.loads(Path(sys.argv[1]).read_text())
    clock = {"mean_ps", "mean_ps_channel_0", "mean_ps_channel_2"} | {
        f"{stat}_{level['rank']}"
        for level in reference["levels"]
        for stat in ("survival", "quantile")
    }
    for rates, expected in (
        (reference["rates_per_ps"], set()),
        ([0.25, 0, 0.75], clock),
        ([2, 0, 2], {"channel_0", "channel_2"}),
    ):
        failed = replay(reference, rates)
        if failed != expected:
            raise SystemExit(
                f"rates {rates}: expected failures {expected}, got {failed}"
            )
