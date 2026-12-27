"""Alternate fresh 20-step NVE runs with energy and virial every step."""

import json
import os
import sys
from importlib import import_module
from time import perf_counter

import atomiverse
from atomiverse.md import MD
from lammps import lammps

from tools.lammps_oracle.pin_coul_long_real import N, configure

replay = import_module("regressions.longrange.coul-long-real.replay")


def measure(case):
    start = perf_counter()
    if case == "cpu":
        driver, frame = replay.prepare(MD, 2.5)
        run = perf_counter()
        driver.run(frame, 20)
        end = perf_counter()
        version = atomiverse.__version__
        energy = float(frame.meta["energy"])
    else:
        with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
            configure(sim, case)
            sim.commands_string(
                "thermo 1\nthermo_style custom step temp pe ke etotal press\nthermo_modify norm no"
            )
            run = perf_counter()
            sim.command("run 20 post no")
            end = perf_counter()
            version = sim.version()
            energy = sim.get_thermo("pe")
            if sim.get_thermo("step") != 20:
                raise RuntimeError("incomplete run")
    row = dict(
        case=case,
        version=version,
        n=N**3,
        steps=20,
        setup_s=run - start,
        t_s=end - run,
        pe=energy,
    )
    if case == "matched":
        row["pe_corrected"] = energy + replay.SELF_OFFSET
    return row


if __name__ == "__main__":
    cases = ("cpu", "matched", "native")
    once = "--once" in sys.argv
    if not once:
        for case in cases:
            measure(case)
    print(
        json.dumps(
            dict(
                load=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
                dt=0.001,
                ranks=1,
                units="lj",
                integrator="NVE",
                diff="ik",
                neighbor="every 1 delay 0 check yes",
                skin=0.3,
                cutoff=2.5,
                order=5,
                alpha=1,
                mesh=[80] * 3,
                thermo=1,
            )
        )
    )
    best = {}
    for _ in range(1 if once else 5):
        for case in cases:
            row = measure(case)
            print(json.dumps(row), flush=True)
            best[case] = min(best.get(case, float("inf")), row["t_s"])
    print(json.dumps(dict(load=os.getloadavg(), best_s=best)))
