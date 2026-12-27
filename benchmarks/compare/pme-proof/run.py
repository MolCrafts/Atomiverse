"""Time single-thread velocity Verlet loops and check the initial periodic state."""

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import molpy
import numpy as np
from atomiverse.longrange import CoulLong, KSpacePME
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from lammps import lammps

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/lammps_oracle"))
from pin_screened_walk import gather

ALPHA, RC, SKIN = 0.48, 12, 0.5
REF_RC = 14
DT, STEPS = 0.0001, 100
EDGE = 13.0
SIDE = EDGE * 3
rng = np.random.default_rng(49871)
sites = np.indices((12,) * 3).reshape(3, -1).T
motif = (sites + 0.5 + rng.uniform(-0.24, 0.24, sites.shape)) * EDGE / 12
charges = 1 - 2 * (sites.sum(axis=1) % 2)
xyz = np.concatenate(
    [motif + np.array(offset) * EDGE for offset in np.ndindex(3, 3, 3)]
)
q = np.tile(charges, 27)


def report(**row):
    print(
        json.dumps(dict(lammps=20250722, n=len(q), **row), allow_nan=False), flush=True
    )


def reference(sim, method, mesh, steps, cutoff=RC):
    direct = method == "ewald"
    side = EDGE if direct else SIDE
    pos, sign = (motif, charges) if direct else (xyz, q)
    sim.commands_string(f"""clear
units lj
atom_style charge
atom_modify map array
region cell block 0 {side} 0 {side} 0 {side} units box
create_box 2 cell
mass * 1""")
    if sim.create_atoms(
        len(sign), None, np.where(sign > 0, 1, 2).tolist(), pos.ravel().tolist()
    ) != len(sign):
        raise ValueError("Incomplete cell")
    sim.commands_string(f"""set type 1 charge 1
set type 2 charge -1
neighbor {SKIN} bin
neigh_modify every 1 delay 0 check yes one 10000 page 1000000""")
    if method == "native":
        sim.commands_string(f"pair_style coul/long {cutoff}\npair_coeff * *")
    else:
        sim.commands_string(f"""pair_style hybrid/overlay coul/long 0.5 lepton {cutoff}
pair_coeff * * coul/long
pair_coeff 1 1 lepton "erfc({ALPHA}*r)/r"
pair_coeff 1 2 lepton "-erfc({ALPHA}*r)/r"
pair_coeff 2 2 lepton "erfc({ALPHA}*r)/r" """)
    if method == "overlay":
        # PPPM::compute_gf_ik uses a rounded 4π. Restore the reciprocal
        # coefficient for C=1. Lepton is independent of dielectric.
        sim.command(f"dielectric {12.5663706 / (4 * np.pi):.17g}")
    setting = (
        f"kmax/ewald {mesh} {mesh} {mesh}"
        if direct
        else f"order 7 mesh {mesh} {mesh} {mesh} diff ik"
    )
    sim.commands_string(f"""pair_modify table 0
kspace_style {"ewald" if direct else "pppm"} 1e-8
kspace_modify gewald {ALPHA} {setting}
compute p all pressure NULL virial
fix integrate all nve
timestep {DT}
thermo 1
thermo_style custom step vol evdwl ecoul elong pe c_p[1] c_p[2] c_p[3] c_p[4] c_p[5] c_p[6]
thermo_modify norm no format float %.17g
run {steps}""")
    raw = gather(sim)
    copies = 27 if direct else 1
    return np.r_[
        raw["energy"][-1] * copies,
        np.tile(raw["force"], copies),
        np.array(raw["virial"]) * copies,
    ]


def cpu(mesh, steps, device="cpu"):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(SIDE)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, len(q) + 1, dtype=np.int32))
    atoms.insert("type_id", np.where(q > 0, 0, 1).astype(np.uint64))
    atoms.insert("charge", q.astype(float))
    atoms.insert("mass", np.ones(len(q)))
    for key, col in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, col.copy())
        atoms.insert("v" + key, np.zeros(len(q)))
    frame["atoms"] = atoms
    md = MD(device=device, units="lj")
    md.enable_profiling("components")
    md.set_neighbor(NeighborList(RC, SKIN))
    md.set_evaluator(CoulLong(ALPHA, RC, 1, 1, 1))
    md.set_evaluator(KSpacePME(ALPHA, SIDE / mesh, 12))
    md.set_integrator(VelocityVerlet(DT))
    md.set_thermo(1)
    if device == "cuda":
        # A pressure consumer requests the full virial tensor, including step zero.
        md.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
    md.run(frame, steps)
    profile = md.profile()
    if profile["steps"] != steps:
        raise ValueError("Incomplete loop")
    atoms = frame["atoms"]
    force = np.column_stack([atoms["f" + axis] for axis in "xyz"])[
        np.argsort(atoms["tag"])
    ]
    return profile["loop_seconds"], np.r_[
        frame.meta["energy"], force.ravel(), frame.meta["stress"]
    ]


def compare(method, mesh, actual, ref):
    if not np.isfinite([actual, ref]).all() or (ref == 0).any():
        raise ValueError("Expected finite nonzero references")
    err = abs(actual / ref - 1)
    report(
        method=method,
        mesh=mesh,
        energy=err[0],
        force=err[1:-6].max(),
        virial=err[-6:].max(),
    )
    return err.max()


def time_round(rep, meshes):
    steps = STEPS if rep else 5
    times = {}
    for method, mesh in meshes.items():
        start = perf_counter()
        if method == "cpu":
            loop, values = cpu(mesh, steps)
        else:
            with TemporaryDirectory() as tmp:
                log = Path(tmp) / "log"
                with lammps(cmdargs=["-log", str(log), "-screen", "none"]) as sim:
                    values = reference(sim, method, mesh, steps)
                loop = float(re.findall(r"Loop time of (\S+) on", log.read_text())[-1])
        report(
            method=method,
            rep=rep,
            steps=steps,
            wall_s=perf_counter() - start,
            loop_s=loop,
            energy=values[0],
        )
        times[method] = loop
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="time only the native PPPM diagnostic after all accuracy checks",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 6),
        default=1,
        help="maximum concurrent rounds (default 1)",
    )
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Set OMP_NUM_THREADS=1 for serial PPPM")
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise ValueError("Use single-rank LAMMPS 20250722")
        ref = reference(sim, "ewald", 16, 0, REF_RC)
        if compare("ewald", 12, reference(sim, "ewald", 12, 0, REF_RC), ref) > 1e-12:
            raise ValueError("Unconverged bulk reference")
        truncated = reference(sim, "ewald", 16, 0)
        if compare("ewald-cutoff", 16, truncated, ref) > 1e-8:
            raise ValueError("Unconverged real-space cutoff")
        meshes = {"cpu": 144, "overlay": 360, "native": 360}
        for method, mesh in meshes.items():
            for size in (mesh, mesh * 5 // 4):
                values = (
                    cpu(size, 0)[1]
                    if method == "cpu"
                    else reference(sim, method, size, 0)
                )
                error = compare(method, size, values, ref)
                if method != "native" and error > 1e-8:
                    raise ValueError(f"{method} at {size} missed the bulk target")
        report(
            load=os.getloadavg(),
            steps=STEPS,
            threads=1,
            jobs=args.jobs,
            native_only=args.native_only,
            alpha=ALPHA,
            cutoff=RC,
            reference_cutoff=REF_RC,
            skin=SKIN,
            dt=DT,
            side=SIDE,
            meshes=meshes,
            orders=[12, 7, 7],
        )

    timed = (
        {"native": meshes["native"]}
        if args.native_only
        else {name: meshes[name] for name in ("cpu", "overlay")}
    )
    # Spawn independent single-rank instances. Forking an initialized MPI
    # runtime can leave workers sharing communicator and file state.
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=get_context("spawn")
    ) as pool:
        pool.submit(time_round, 0, timed).result()
        rounds = [pool.submit(time_round, rep, timed) for rep in range(1, 6)]
        results = [future.result() for future in rounds]
    best = {name: min(row[name] for row in results) for name in timed}
    if args.native_only:
        report(load=os.getloadavg(), steps=STEPS, native_s=best["native"])
    else:
        report(
            load=os.getloadavg(),
            steps=STEPS,
            t_s=best["cpu"],
            t_oracle_s=best["overlay"],
        )


if __name__ == "__main__":
    main()
