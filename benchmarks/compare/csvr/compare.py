"""Compare public MD CSVR kinetic energy moments with LAMMPS and Gamma(f/2, 1)."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.lammps_oracle.pin_csvr import (
    BLOCKS,
    DAMPING,
    STEPS,
    TEMPERATURE,
    bath,
    initial,
)

DT = 0.002


def moments(samples):
    """Rows are independent trajectories. Columns are observations within one run."""
    values = np.asarray(samples, dtype=np.float64)
    if values.shape != (BLOCKS, len(STEPS)) or not np.isfinite(values).all():
        raise ValueError("invalid or incomplete CSVR samples")
    blocks = np.stack([values.mean(axis=1), values.var(axis=1, ddof=1)])
    estimates = blocks.mean(axis=1)
    errors = blocks.std(axis=1, ddof=1) / np.sqrt(BLOCKS)
    if not (
        np.isfinite(estimates).all()
        and np.isfinite(errors).all()
        and (errors > 0).all()
    ):
        raise ValueError("invalid estimate or degenerate uncertainty")
    return estimates, errors


def comparisons(samples, oracle, exact, device="cpu"):
    estimates, se = moments(samples)
    reference, ref_se = moments(oracle)
    for i, statistic in enumerate(("mean", "variance")):
        for check, difference, error in (
            (f"{device}-canonical", estimates[i] - exact, se[i]),
            ("lammps-canonical", reference[i] - exact, ref_se[i]),
            (
                f"{device}-lammps",
                estimates[i] - reference[i],
                np.hypot(se[i], ref_se[i]),
            ),
        ):
            yield dict(
                statistic=statistic,
                check=check,
                **{device: estimates[i], f"{device}_se": se[i]},
                lammps=reference[i],
                lammps_se=ref_se[i],
                canonical=exact,
                threshold=5 * error,
                z=difference / error,
                passed=bool(abs(difference) <= 5 * error),
            )


def trajectory(case, seed, lengths, x, v, types, masses, epsilon, device="cpu"):
    import atomiverse as av
    import molpy
    from atomiverse.md.thermostat import CSVR

    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts(lengths, [0.0] * 3)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(x) + 1, dtype=np.int32))
    atoms.insert("type_id", types.astype(np.uint32))
    atoms.insert("mass", masses)
    for axis, pos, vel in zip("xyz", x.T, v.T):
        atoms.insert(axis, pos.copy())
        atoms.insert("v" + axis, vel.copy())
    frame["atoms"] = atoms
    sim = av.MD(device=device, units="lj")
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(epsilon, 1.0, 2.5, energy_shift=True))
    sim.set_integrator(av.VelocityVerlet(DT))
    group = {"types": [2], "bias": "com"} if case == "B" else {}
    sim.set_thermostat(CSVR(TEMPERATURE, DAMPING, DT, seed, **group))
    return sim, frame


def sample(case, seed, device="cpu"):
    x, v, types = initial(case)
    sim, frame = trajectory(
        case, seed, [16.0] * 3, x, v, types, types.astype(float), 0.0, device
    )
    sim.run(frame, 200)
    energy = []
    for step in STEPS:
        sim.run(frame, 100)
        if device == "cpu" and sim.profile()["steps"] != step:
            raise RuntimeError(f"missing CSVR sample at {step}")
        atoms = frame["atoms"]
        m = np.asarray(atoms["mass"])
        velocity = np.column_stack([np.asarray(atoms[k]) for k in ("vx", "vy", "vz")])
        if case == "B":
            sel = np.asarray(atoms["type_id"]) == 2
            m, velocity = m[sel], velocity[sel]
            velocity -= np.average(velocity, axis=0, weights=m)
        energy.append(0.5 * np.sum(m[:, None] * velocity**2))
    return energy


def quiet_worker():
    # Native MD prints a summary after each chunk. Keep the parent JSON stream clean.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)


def paired_error(samples, cpu):
    """Compare every graph sample to a CPU run with checked step counts."""
    moments(cpu)
    moments(samples)
    error = np.abs(np.asarray(samples) - cpu)
    bound = 1e-9 * np.abs(cpu)
    if np.any(error > bound):
        raise ValueError("CSVR CPU/CUDA sample mismatch")
    return float(
        np.max(np.divide(error, np.abs(cpu), out=np.zeros_like(error), where=bound > 0))
    )


def compare(path, device="cpu", cpu_samples=None):
    import atomiverse as av

    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != 2 * BLOCKS:
        raise ValueError("expected both complete CSVR cases")
    passed = True
    saved = {}
    with ProcessPoolExecutor(
        max_workers=16 if device == "cpu" else 1, initializer=quiet_worker
    ) as pool:
        for i, case in enumerate(("A", "B")):
            oracle = []
            for b, row in enumerate(records[i * BLOCKS : (i + 1) * BLOCKS]):
                if (row["version"], row["case"], row["seed"], row["steps"]) != (
                    20250722,
                    case,
                    10001 + 10000 * i + b,
                    list(STEPS),
                ):
                    raise ValueError("incorrect LAMMPS version or sampling schedule")
                oracle.append(row["K"])
            jobs = [
                pool.submit(sample, case, 30001 + 10000 * i + b, device)
                for b in range(BLOCKS)
            ]
            samples = [job.result() for job in jobs]
            if device == "cuda":
                with np.load(cpu_samples) as cpu:
                    print(
                        json.dumps(
                            dict(
                                case=case,
                                max_relative_error=paired_error(samples, cpu[case]),
                            )
                        ),
                        flush=True,
                    )
            else:
                saved[case] = samples
            for result in comparisons(samples, oracle, (22.5, 10.5)[i], device):
                print(
                    json.dumps(
                        dict(
                            case=case,
                            device=device,
                            atomiverse_version=av.__version__,
                            lammps_version=20250722,
                            **result,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
                passed &= result["passed"]
    if device == "cpu" and cpu_samples and passed:
        np.savez(cpu_samples, **saved)
    return passed


def timing():
    import atomiverse as av
    from lammps import lammps
    from benchmarks.compare.berendsen.compare import (
        ARGS,
        STEPS as count,
        WARM,
        liquid,
    )

    settings = dict(
        atoms=50000,
        threads=1,
        ranks=1,
        dt=DT,
        T=TEMPERATURE,
        tau=DAMPING,
        warmup=WARM,
        steps=count,
        cutoff=2.5,
        skin=0.3,
        density=0.8442,
        atomiverse=av.__version__,
        lammps=20250722,
    )
    lengths, x, v = liquid()
    types = np.arange(len(x)) % 2 + 1
    for case in ("A", "B"):
        times = []
        before = os.getloadavg()
        for _ in range(5):
            sim, frame = trajectory(
                case, 7311, lengths, x, v, types, np.ones(len(x)), 1.0
            )
            sim.run(frame, WARM)
            start = perf_counter()
            sim.run(frame, count)
            cpu = perf_counter() - start
            with lammps(cmdargs=ARGS) as ref:
                ref.commands_string(f"""units lj
region cell block 0 {lengths[0]} 0 {lengths[1]} 0 {lengths[2]} units box
create_box 2 cell""")
                if ref.create_atoms(
                    len(x), None, types.tolist(), x.ravel(), v.ravel()
                ) != len(x):
                    raise RuntimeError("incomplete liquid")
                ref.commands_string(f"""mass * 1
pair_style lj/cut 2.5
pair_coeff * * 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify delay 0 every 1 check yes
thermo 0
timestep {DT}
fix integrate all nve
{bath(case, 7311)}
run {WARM} post no""")
                start = perf_counter()
                ref.command(f"run {count} pre no post no")
                times.append((cpu, perf_counter() - start))
        best, oracle = np.min(times, axis=0)
        print(
            json.dumps(
                dict(
                    **settings,
                    case=case,
                    load_before=before,
                    load_after=os.getloadavg(),
                    trials=times,
                    t_s=best,
                    t_oracle_s=oracle,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("pin", nargs="?", type=Path)
    mode.add_argument("--timing", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--cpu-samples",
        type=Path,
        help="NPZ written by CPU and required for CUDA parity",
    )
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        parser.error("set OMP_NUM_THREADS=1")
    if args.timing:
        if args.device != "cpu" or args.cpu_samples:
            parser.error("--timing compares CPU and LAMMPS only")
        timing()
    elif args.device == "cuda" and not args.cpu_samples:
        parser.error("CUDA requires --cpu-samples from the CPU comparison")
    elif not compare(args.pin, args.device, args.cpu_samples):
        raise SystemExit("CSVR moment gate failed")
