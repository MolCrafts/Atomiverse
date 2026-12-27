"""Replay the shifted LJ vapor through the public NPT sampler and Evaluate."""

import json
import math
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

archive = Path(__file__).with_name("REFERENCE.md").read_text(encoding="utf-8")
section = archive.partition("## Reference — NPT ")[2].partition("\n## ")[0]
PIN = json.loads(section.partition("```json")[2].partition("```")[0])
if PIN.get("reference") != "Frenkel & Smit 2e section 5.4, McQuarrie 12-30":
    raise ValueError("unexpected NPT reference in REFERENCE.md")

N = PIN["N"]
MEAN = PIN["mean"]
BATCHES = 40
PER_BATCH = 1000
STRIDE = 10
WARMUP = 20_000


def sample(frame, mc):
    """Continue one chain, using only the exported cell for the moments."""
    if mc.run(frame, WARMUP) != WARMUP:
        raise RuntimeError("incomplete equilibration")
    batches = []
    squares = 0.0
    trials = WARMUP
    for _ in range(BATCHES):
        total = 0.0
        for _ in range(PER_BATCH):
            trials += STRIDE
            if mc.run(frame, STRIDE) != STRIDE or mc.attempts() != trials:
                raise RuntimeError(f"incomplete sampling at trial {trials}")
            if mc.n_atoms() != N or len(frame["atoms"]["x"]) != N:
                raise RuntimeError(f"atom count changed at trial {trials}")
            volume = frame.box.volume()
            if not (
                math.isfinite(volume)
                and volume > 0
                and math.isclose(volume, mc.current_volume(), rel_tol=1e-10)
            ):
                raise RuntimeError(f"invalid exported volume at trial {trials}")
            delta = volume - MEAN
            total += delta
            squares += delta * delta
        batches.append(total / PER_BATCH)
    offset = math.fsum(batches) / BATCHES
    se = math.sqrt(
        math.fsum((b - offset) ** 2 for b in batches) / ((BATCHES - 1) * BATCHES)
    )
    width = math.sqrt(squares / (BATCHES * PER_BATCH) - offset**2)
    return MEAN + offset, width, se


def compare(mean, width, se, book, evaluated, counts):
    """Apply the archived gates independently, including the strict model choice."""
    if not all(
        map(
            math.isfinite,
            (mean, width, se, book, evaluated, *[c["ratio"] for c in counts.values()]),
        )
    ):
        raise ValueError("nonfinite NPT result")
    distance = abs(mean - MEAN)
    competing = abs(mean - PIN["competing_mean"])
    bound = 3 * se + 0.002 * MEAN
    width_error = abs(width / PIN["width"] - 1)
    energy_error = abs(book - evaluated)
    energy_bound = 1e-9 * abs(evaluated) + 1e-12
    gates = dict(
        mean=distance <= bound,
        model=distance < competing,
        width=width_error <= 0.15,
        energy=energy_error <= energy_bound,
        acceptance=all(c["ratio"] > 0.01 for c in counts.values()),
    )
    return dict(
        mean=mean,
        se=se,
        distance=distance,
        competing_distance=competing,
        mean_bound=bound,
        width=width,
        width_error=width_error,
        width_bound=0.15,
        counts=counts,
        acceptance_min=0.01,
        book=book,
        evaluated=evaluated,
        energy_error=energy_error,
        energy_bound=energy_bound,
        gates=gates,
    )


if __name__ == "__main__":
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    length = PIN["initial_volume"] ** (1 / 3)
    frame.box = molpy.Box.cube(length)
    atoms = molpy.Block()
    indices = np.arange(N)
    for axis, stride in zip("xyz", (1, 5, 25), strict=True):
        atoms.insert(axis, (indices // stride % 5 + 0.5) * (length / 5))
    atoms.insert("mass", np.full(N, 39.948))
    atoms.insert("type_id", np.ones(N, dtype=np.uint32))
    atoms.insert("atomic_number", np.full(N, 18, dtype=np.uint32))
    frame["atoms"] = atoms

    mc = av.NptMC(PIN["T"], PIN["P"], 1337, units="lj")
    check = av.Evaluate(device="cpu", units="lj")
    for driver in (mc, check):
        driver.set_evaluator(av.PairLJCut(PIN["epsilon"], PIN["sigma"], PIN["rc"]))
        driver.set_neighbor(av.NeighborList(PIN["rc"], 1.0))
    mc.set_mover(
        av.MoveSelector()
        .add(av.TranslateMove(0.4 * PIN["sigma"]), 0.5)
        .add(av.VolumeMove(PIN["dv_max"]), 0.5)
    )
    start = perf_counter()
    mean, width, se = sample(frame, mc)
    elapsed = perf_counter() - start
    counts = {
        verb: dict(
            attempts=mc.attempts(verb),
            accepts=mc.accepts(verb),
            ratio=mc.acceptance_ratio(verb),
        )
        for verb in ("displace", "box")
    }
    for key, aggregate in (("attempts", mc.attempts()), ("accepts", mc.accepts())):
        if sum(c[key] for c in counts.values()) != aggregate:
            raise RuntimeError(f"inconsistent cumulative {key}")
    book = mc.current_energy()
    check.run(frame)
    evaluated = frame.meta["energy"]
    result = compare(mean, width, se, book, evaluated, counts)
    result.update(N=N, trials=mc.attempts(), samples=BATCHES * PER_BATCH, t_s=elapsed)
    print(json.dumps(result, allow_nan=False))
    if not all(result["gates"].values()):
        raise SystemExit("NPT volume replay failed")

    # A frozen chain at the target can pass the mean. Give the competing
    # model enough SE to pass it too, isolating the strict discriminator.
    for gate, control in (
        ("width", compare(MEAN, 0, 0, book, evaluated, counts)),
        (
            "model",
            compare(
                PIN["competing_mean"],
                width,
                PIN["signature"] / 3,
                book,
                evaluated,
                counts,
            ),
        ),
        ("energy", compare(mean, width, se, evaluated + 1, evaluated, counts)),
    ):
        if [key for key, passed in control["gates"].items() if not passed] != [gate]:
            raise SystemExit(f"negative control did not isolate {gate}")
