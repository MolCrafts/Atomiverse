"""Time matched public Verlet calls from one equilibrated LJ liquid."""

import argparse
import json
import os
from time import perf_counter

import atomiverse as av
import numpy as np
from replay import DT, system

N = 36**3
SIDE = (N / 0.8) ** (1 / 3)
RUNS = (300, 0, 100, 100, 100, 100, 100)
DECK = """
clear
units lj
atom_style atomic
atom_modify map array
lattice sc 0.8
region cell block 0 36 0 36 0 36
create_box 1 cell
create_atoms 1 box
mass 1 1
pair_style lj/cut 2.5
pair_coeff * * 1 1
pair_modify shift no
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
run_style verlet
timestep {DT}
fix integrate all nve
fix bath all langevin 1 {stop} 1 1327
thermo 0
thermo_style custom step pe ke
thermo_modify norm no
"""


def timed_run(x, v, steps, device, stop, *, profile_cuda=False):
    md, frame = system(
        x, v, np.ones(N), SIDE, 1, pair=True, device=device, temperature_stop=stop
    )
    md.set_run_span(0, steps or 100)
    if profile_cuda:
        md.enable_profiling()
    start = perf_counter()
    md.run(frame, steps)
    elapsed = perf_counter() - start
    pe = frame.meta["energy"]
    if not np.isfinite(pe):
        raise ValueError("nonfinite liquid energy")
    profile = md.profile()
    if (device == "cpu" or profile_cuda) and profile["steps"] != steps:
        raise ValueError((device, profile["steps"], steps))
    return elapsed, pe, profile


def benchmark(sim, save, stop):
    if (
        sim.version() != 20250722
        or sim.extract_setting("world_size") != 1
        or os.getenv("OMP_NUM_THREADS") != "1"
    ):
        raise ValueError("Use LAMMPS 20250722 with one rank and one thread")
    settings = dict(
        lammps=sim.version(),
        atomiverse=av.__version__,
        atoms=N,
        threads=1,
        ranks=1,
        dt=DT,
        density=0.8,
        cutoff=2.5,
        skin=0.3,
        delay=0,
        every=1,
        check=True,
        T_start=1,
        T_stop=stop,
        damp=1,
        seed=1327,
        integrator="Verlet",
        thermo="endpoints",
        warmup=300,
        steps=100,
    )
    print(json.dumps(dict(**settings, load_before=os.getloadavg())), flush=True)
    sim.commands_string(
        DECK.format(DT=DT, stop=1) + "velocity all create 1 5317\nrun 1000 post no"
    )
    initial = {k: sim.gather_atoms(k, 1, 3) for k in "xv"}
    x, v = (np.ctypeslib.as_array(initial[k]).reshape(N, 3) for k in "xv")
    if save:
        np.savez(save, x=x, v=v)
    times = []
    # Reinitialize after warmup so both timed trajectories start at the same
    # coordinates and velocities despite different random streams.
    deck = DECK.format(DT=DT, stop=stop)
    for steps in RUNS:
        cpu, pe, profile = timed_run(x, v, steps, "cpu", stop)
        sim.commands_string(deck)
        for k, values in initial.items():
            sim.scatter_atoms(k, 1, 3, values)
        start = perf_counter()
        sim.command(f"run {steps} start 0 stop {steps or 100} post no")
        oracle = perf_counter() - start
        completed = int(sim.get_thermo("step"))
        if completed != steps:
            raise ValueError((completed, steps))
        ref = sim.get_thermo("pe")
        if not np.isfinite(ref):
            raise ValueError("nonfinite liquid energy")
        if not steps:
            np.testing.assert_allclose(pe, ref, rtol=1e-8, atol=0)
        if steps == 100:
            times.append((cpu, oracle))
        print(
            json.dumps(
                dict(
                    **settings,
                    actual_cpu=profile["steps"],
                    actual_lammps=completed,
                    cpu_s=cpu,
                    oracle_s=oracle,
                    cpu_loop_s=profile["loop_seconds"],
                    cpu_pe=pe,
                    oracle_pe=ref,
                )
            ),
            flush=True,
        )
    cpu, oracle = np.min(times, axis=0)
    print(
        json.dumps(
            dict(
                **settings,
                t_s=cpu,
                t_oracle_s=oracle,
                load_after=os.getloadavg(),
                sites={s["key"]: s["total_s"] for s in profile["sites"]},
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ramp",
        dest="stop",
        action="store_const",
        const=1.5,
        default=1,
        help="heat from 1 to 1.5 instead of holding T=1",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", help="save equilibrated liquid to NPZ")
    mode.add_argument("--gpu", help="time both backends from saved NPZ")
    args = parser.parse_args()
    if args.gpu:
        with np.load(args.gpu) as data:
            x, v = data["x"], data["v"]
        print(
            json.dumps(
                dict(atoms=N, load_before=os.getloadavg(), atomiverse=av.__version__)
            ),
            flush=True,
        )
        # CUDA records step counts only with profiling, which disables graphs.
        # Check each length separately so the timed calls use normal execution.
        for steps in dict.fromkeys(RUNS):
            timed_run(x, v, steps, "cuda", args.stop, profile_cuda=True)
        for steps in RUNS:
            for device in ("cpu", "cuda"):
                elapsed, pe, _ = timed_run(x, v, steps, device, args.stop)
                if not steps:
                    if device == "cpu":
                        setup_pe = pe
                    else:
                        np.testing.assert_allclose(pe, setup_pe, rtol=1e-9, atol=0)
                print(
                    json.dumps(
                        dict(
                            atoms=N,
                            T_stop=args.stop,
                            steps=steps,
                            device=device,
                            t_s=elapsed,
                            pe=pe,
                            load=os.getloadavg(),
                        )
                    ),
                    flush=True,
                )
    else:
        from lammps import lammps

        with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
            benchmark(sim, args.save, args.stop)
