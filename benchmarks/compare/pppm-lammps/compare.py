"""Single-rank ik PPPM on a neutral liquid, with and without x deformation."""

import argparse
import json
import os
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from lammps import lammps

from benchmarks.compare.berendsen.compare import ARGS, liquid

DT, WARM, STEPS = 0.001, 3, 20
ALPHA, CUTOFF, SKIN = 0.8, 3.4, 0.3
ORDER, MESH = 5, (64, 64, 54)


def atomiverse(lengths, xyz, v, charges, rate, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho(lengths)
    atoms = molpy.Block()
    for i, k in enumerate("xyz"):
        atoms.insert(k, xyz[:, i].copy())
        atoms.insert("v" + k, v[:, i].copy())
    atoms.insert("charge", charges.copy())
    atoms.insert("type_id", (charges < 0).astype(np.uint64))
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    p = av.KSpacePPPM.from_accuracy(
        frame, 1e-4, CUTOFF, order=ORDER, alpha=ALPHA, mesh=MESH, units="lj"
    )
    np.testing.assert_array_equal(p.mesh, MESH)
    md = av.MD(dt=DT, units="lj", device=device)
    md.set_neighbor(av.NeighborList(CUTOFF, SKIN))
    md.set_evaluator(av.CoulLong(p.alpha, CUTOFF))
    md.set_evaluator(p)
    md.set_thermo(
        1, keywords=["step", "pe", "ke", "temp", "press"] if device == "cuda" else None
    )
    if rate:
        md.set_deform("erate", rate, DT, axis=0)
    start = perf_counter()
    md.build()
    md.run(frame, 0)
    setup = perf_counter() - start
    md.run(frame, WARM)
    start = perf_counter()
    md.run(frame, STEPS)
    elapsed = perf_counter() - start
    return setup, elapsed, np.array(frame.box.matrix), frame.meta["energy"]


def oracle(sim, lengths, xyz, v, charges, rate):
    x, y, z = lengths
    sim.commands_string(f"""
clear
units lj
atom_style charge
region cell block 0 {x} 0 {y} 0 {z} units box
create_box 2 cell
mass * 1
""")
    types = 1 + (charges < 0)
    if sim.create_atoms(len(xyz), None, types.tolist(), xyz.ravel(), v.ravel()) != len(
        xyz
    ):
        raise ValueError("Incomplete cell")
    sim.commands_string(f"""
set type 1 charge 1
set type 2 charge -1
pair_style coul/long {CUTOFF}
pair_coeff * *
pair_modify table 0
kspace_style pppm 1e-4
kspace_modify diff ik order {ORDER} gewald {ALPHA} mesh {" ".join(map(str, MESH))}
neighbor {SKIN} bin
neigh_modify delay 0 every 1 check yes
fix integrate all nve
timestep {DT}
thermo_style custom step pe ke temp press
thermo_modify norm no
thermo 1
""")
    if rate:
        sim.command(f"fix stretch all deform 1 x erate {rate} remap x units box")
    run = f"start 0 stop {WARM + STEPS} post no"
    start = perf_counter()
    sim.command(f"run 0 {run}")
    setup = perf_counter() - start
    sim.command(f"run {WARM} pre no {run}")
    start = perf_counter()
    sim.command(f"run {STEPS} pre no {run}")
    elapsed = perf_counter() - start
    if sim.get_thermo("step") != WARM + STEPS:
        raise ValueError("Incomplete integration")
    cell = np.diag([sim.get_thermo(k) for k in ("lx", "ly", "lz")])
    energy = sim.get_thermo("pe")
    # fix deform applies the remap at the end of the step. Recompute on
    # that final cell outside the timed region for a separate diagnostic.
    sim.command("run 0 post no")
    return setup, elapsed, cell, energy, sim.get_thermo("pe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also time CUDA MD")
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Set OMP_NUM_THREADS=1 for both engines")
    devices = ("cpu", "cuda") if args.cuda else ("cpu",)
    lengths, xyz, v = liquid()
    charges = np.random.default_rng(812).permutation(
        np.tile([1.0, -1.0], len(xyz) // 2)
    )
    with lammps(cmdargs=ARGS) as sim:
        for rate in (0.0, 1.0):
            expected = np.diag(lengths)
            expected[0, 0] *= 1 + rate * DT * (WARM + STEPS)
            before = os.getloadavg()
            trials = []
            for _ in range(5):
                trial = {}
                for device in devices:
                    setup, elapsed, cell, pe = atomiverse(
                        lengths, xyz, v, charges, rate, device
                    )
                    np.testing.assert_allclose(cell, expected, rtol=1e-12, atol=0)
                    if device == "cpu":
                        cpu_cell = cell.tolist()
                    prefix = "" if device == "cpu" else "cuda_"
                    trial[device] = elapsed
                    trial[prefix + "setup_s"] = setup
                    trial[prefix + "pe"] = pe
                init, ref, h, energy, refreshed = oracle(
                    sim, lengths, xyz, v, charges, rate
                )
                np.testing.assert_allclose(h, expected, rtol=1e-12, atol=0)
                trial.update(
                    oracle_setup_s=init,
                    lammps=ref,
                    oracle_pe=energy,
                    oracle_run0_pe=refreshed,
                )
                trials.append(trial)
            result = {
                "atoms": len(xyz),
                "density": 0.8442,
                "threads": 1,
                "dt": DT,
                "steps": STEPS,
                "warm": WARM,
                "order": ORDER,
                "mesh": MESH,
                "cutoff": CUTOFF,
                "alpha": ALPHA,
                "skin": SKIN,
                "erate": rate,
                "cell": cpu_cell,
                "load_before": before,
                "load_after": os.getloadavg(),
                "atomiverse": av.__version__,
                "lammps": sim.version(),
                "trials": trials,
                "t_s": min(r["cpu"] for r in trials),
                "t_oracle_s": min(r["lammps"] for r in trials),
            }
            if args.cuda:
                result["t_cuda_s"] = min(r["cuda"] for r in trials)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
