"""Replay ordinary Verlet pins or summarize the LAMMPS free-particle samples."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

PINS = (
    Path(__file__).resolve().parents[3]
    / "regressions/md/langevin/lammps-20250722.jsonl"
)
STEPS = (0, 1, 3, 7, 12)
NOISE = (0, 1, 2, 12)
DT = 0.004
# Two Box–Muller pairs consume four stream increments per tag and step.
NOISE_SEEDS = range(23456, 23485, 4)
DIFFUSION_SEEDS = range(34567, 34596, 4)


def check_components(samples):
    # One row per checkpoint, replica and axis, ordered by atom tag.
    streams = samples.swapaxes(-1, -2).reshape(-1, samples.shape[-2])
    if len(np.unique(streams, axis=0)) != len(streams):
        raise ValueError("repeated component stream")


def moments(raw, seeds):
    if raw.shape != (8, 4, 2, 4096, 3) or not np.isfinite(raw).all():
        raise ValueError("invalid force or velocity samples")
    force, velocity = raw.transpose(2, 1, 0, 3, 4).reshape(2, 4, -1)
    drift = velocity - np.where(np.array(NOISE)[:, None], DT * force / 2, 0)
    z = (force + drift) / np.sqrt(2 / DT)
    check_components(z.reshape(4, 8, 4096, 3))
    return dict(
        seeds=list(seeds),
        steps=list(NOISE),
        mean=z.mean(axis=1).tolist(),
        second=(z * z).mean(axis=1).tolist(),
        correlation=np.diag(np.corrcoef(z[:3]), 1).tolist(),
    )


def system(
    x,
    v,
    mass,
    side,
    temperature,
    damp=1,
    seed=1327,
    *,
    device="cpu",
    pair=False,
    types=1,
    units="lj",
    dt=DT,
    thermostat_dt=None,
    temperature_stop=None,
):
    import atomiverse as av
    import molpy

    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(side)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(x) + 1, dtype=np.int32))
    atoms.insert("mass", mass.copy())
    atoms.insert("type_id", np.broadcast_to(types, len(x)).astype(np.uint64))
    for axis, pos, vel in zip("xyz", x.T, v.T, strict=True):
        atoms.insert(axis, pos.copy())
        atoms.insert("v" + axis, vel.copy())
    frame["atoms"] = atoms
    md = av.MD(device=device, units=units)
    md.set_integrator(av.VelocityVerlet(dt))
    if pair:
        md.set_neighbor(av.NeighborList(2.5, 0.3))
        md.set_evaluator(av.PairLJCut(1.0, 1.0, 2.5, energy_shift=False))
    if temperature is not None:
        md.set_thermostat(
            av.Langevin(
                temperature,
                temperature if temperature_stop is None else temperature_stop,
                damp,
                thermostat_dt or dt,
                seed,
            )
        )
    return md, frame


def columns(frame, prefix):
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    order = np.argsort(tags)
    np.testing.assert_array_equal(tags[order], np.arange(1, len(tags) + 1))
    return np.column_stack([atoms[prefix + a] for a in "xyz"])[order]


def advance(md, frame, steps):
    md.run(frame, steps)
    return dict(
        x=columns(frame, "").ravel(),
        v=columns(frame, "v").ravel(),
        f=columns(frame, "f").ravel(),
        energy=frame.meta["energy"],
        kinetic=frame.meta["kinetic"],
    )


def compare(actual, reference, tol):
    worst = 0.0
    for key in actual:
        a, b = np.asarray(actual[key]), np.asarray(reference[key])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(("invalid data", key))
        err = abs(a - b)
        if not np.all(err <= np.where(b == 0, 1e-12, tol * abs(b))):
            raise ValueError((key, a, b))
        worst = max(worst, float(np.max(err / np.where(b == 0, 1, abs(b)))))
    return worst


def reject(f, reference, tol):
    try:
        compare(dict(f=f), dict(f=reference), tol)
    except ValueError as error:
        if error.args[0][0] == "f":
            return
        raise
    raise AssertionError("force control passed")


def trajectories(pins, device="cpu"):
    liquid = partial(system, device=device, pair=True, types=[1, 2, 1])
    initial = pins[0]
    x, v = (np.reshape(initial[k], (3, 3)) for k in "xv")
    args = (x, v, np.array([1.0, 2.0, 1.0]), 9.0)
    parity = 0.0
    setup = []
    worst = 0.0
    for pin, (drag, step) in zip(
        pins, [(d, s) for d in (False, True) for s in STEPS], strict=True
    ):
        if (
            pin["version"],
            pin["drag"],
            pin["step"],
            pin["dt"],
            pin["boltz"],
            pin["ftm2v"],
            pin["mvv2e"],
        ) != (20250722, drag, step, DT, 1, 1, 1):
            raise ValueError("unexpected Verlet pin")
        result = advance(*liquid(*args, 0 if drag else None), step)
        worst = max(worst, compare(result, pin, 1e-8))
        if device == "cuda":
            cpu = system(*args, 0 if drag else None, pair=True, types=[1, 2, 1])
            parity = max(parity, compare(result, advance(*cpu, step), 1e-9))
        if step == 0:
            setup.append(result["f"])
    reference = np.subtract(pins[len(STEPS)]["f"], initial["f"])
    worst = max(worst, compare(dict(f=setup[1] - setup[0]), dict(f=reference), 1e-8))
    reject(
        advance(*liquid(*args, 0, damp=1.1), 0)["f"] - setup[0],
        reference,
        1e-8,
    )
    continued = liquid(*args, 1, thermostat_dt=2 * DT)
    prefix = 0
    boundary = 0.0
    for chunk in (0, 3, 4, 5):
        prefix += chunk
        state = advance(*continued, chunk)
        fresh = advance(*liquid(*args, 1), prefix)
        boundary = max(boundary, compare(state, fresh, 1e-9))
        if prefix == 7:
            state["f"][0] += 1
            reject(state["f"], fresh["f"], 1e-9)
    print(
        json.dumps(
            dict(
                lammps=20250722,
                drag_max_error=worst,
                cpu_cuda_max_error=parity if device == "cuda" else None,
                continuation_max_error=boundary,
                controls=2,
            )
        )
    )


def noise(pin, device="cpu"):
    if (
        pin["version"] != 20250722
        or pin["seeds"] != list(range(12345, 12353))
        or pin["steps"] != list(NOISE)
    ):
        raise ValueError("unexpected noise pin")
    x = np.indices((16, 16, 16), dtype=float).reshape(3, -1).T
    raw = np.empty((8, 4, 2, 4096, 3))
    for i, seed in enumerate(NOISE_SEEDS):
        for j, step in enumerate(NOISE):
            md, frame = system(
                x,
                np.zeros_like(x),
                np.ones(len(x)),
                16.0,
                1.0,
                device=device,
                seed=seed,
                thermostat_dt=2 * DT,
            )
            md.run(frame, step)
            raw[i, j] = [columns(frame, k) for k in "fv"]
    result = moments(raw, NOISE_SEEDS)
    bound = 5 / np.sqrt(8 * 4096 * 3)
    for key, target, limit in (
        ("mean", 0, bound),
        ("second", 1, bound * np.sqrt(2)),
        ("correlation", 0, bound),
    ):
        a, b = np.array(result[key]), np.array(pin[key])
        if a.shape != b.shape or not (
            np.all(abs(a - target) <= limit)
            and np.all(abs(b - target) <= limit)
            and np.all(abs(a - b) <= np.sqrt(2) * limit)
        ):
            raise ValueError((key, a, b, limit))
    print(json.dumps({device: result, "lammps": pin}))


def diffusion(device="cpu"):
    kb = 1.380649e-23 * 6.02214076e23 / 4184
    mvv2e = 1.0e7 / 4184
    temperature = 0.02 * mvv2e / (kb * 10)
    x = np.full((50, 3), 500.0)
    ratios = []
    displacements = []
    for seed in DIFFUSION_SEEDS:
        md, frame = system(
            x,
            np.zeros_like(x),
            np.ones(50),
            1000.0,
            temperature,
            10,
            seed,
            device=device,
            units="real",
            dt=0.5,
        )
        md.run(frame, 2000)
        delta = columns(frame, "") + 1000 * columns(frame, "i") - x
        displacements.append(delta)
        ratios.append(float(np.sum(delta**2) / (50 * 6 * 0.02 * 1000)))
    check_components(np.stack(displacements))
    pooled = float(np.mean(ratios))
    print(
        json.dumps(
            dict(
                temperature=temperature,
                first_seed=DIFFUSION_SEEDS.start,
                seeds=list(DIFFUSION_SEEDS),
                ratios=ratios,
                pooled=pooled,
            )
        )
    )
    if not 0.7 <= pooled <= 1.3:
        raise ValueError("Einstein diffusion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=Path, help="print the noise pin from raw LAMMPS samples"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.samples:
        with np.load(args.samples) as archive:
            seeds = range(12345, 12353)
            np.testing.assert_array_equal(archive["seeds"], list(seeds))
            np.testing.assert_array_equal(archive["steps"], NOISE)
            print(
                json.dumps(
                    dict(
                        version=int(archive["version"]),
                        **moments(archive["raw"], seeds),
                    ),
                    allow_nan=False,
                )
            )
    else:
        *pins, pin = map(json.loads, PINS.read_text().splitlines())
        trajectories(pins, args.device)
        noise(pin, args.device)
        diffusion(args.device)
