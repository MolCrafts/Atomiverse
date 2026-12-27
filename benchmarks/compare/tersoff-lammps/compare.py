"""Check public Evaluate against archived Tersoff pins and time a bulk Si cell."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import atomiverse as av
import lammps
import molpy
import numpy as np
from tools.lammps_oracle.pin_radial import observables

INPUT = Path("tools/lammps_oracle/inputs/tersoff")
POTENTIALS = Path(lammps.__file__).parent / "share/lammps/potentials"
SKIN = 0.3


def evaluate_setup(term, cell, xyz, numbers, tags):
    frame = molpy.Frame()
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell))
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, col in zip("xyz", xyz.T):
        atoms.insert(key, col.copy())
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint64))
    atoms.insert("tag", tags.copy())
    atoms.insert("type_id", np.zeros(len(tags), dtype=np.uint64))
    frame["atoms"] = atoms
    driver = av.Evaluate(device="cpu", units="metal")
    driver.set_neighbor(av.NeighborList(term.neighbor_cutoff, SKIN)).set_evaluator(term)
    driver.build()
    return driver, frame


def check(frame, expected):
    atoms = frame["atoms"]
    forces = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
    actual = np.r_[
        frame.meta["energy"],
        forces[np.argsort(atoms["tag"])].ravel(),
        frame.meta["stress"],
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0, equal_nan=False)
    return float(
        np.max(abs(actual - expected) / np.where(expected == 0, 1, abs(expected)))
    )


def pins():
    records = (
        Path("regressions/forcefield/tersoff/lammps-20250722.jsonl")
        .read_text()
        .splitlines()
    )
    rows = iter((INPUT / "cases").read_text().splitlines())
    for line in records:
        pin = json.loads(line)
        case, file, names, shift, *box, n = next(rows).split()
        assert case == pin["case"] and names.split(",") == pin["mapping"]
        x, y, z, xy, xz, yz = map(float, box)
        cell = [[x, xy, xz], [0, y, yz], [0, 0, z]]
        atoms = np.array([next(rows).split() for _ in range(int(n))], dtype=float)
        path = (INPUT if file == "custom" else POTENTIALS) / pin["potential"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin["potential_sha256"]
        mapping = {14 if name == "Si" else 6: name for name in pin["mapping"]}
        numbers = np.array(list(mapping))[atoms[:, 0].astype(int) - 1]
        tags = np.arange(1, len(atoms) + 1, dtype=np.int32)
        term = av.Tersoff(path.read_text(), mapping, float(shift))
        error = 0
        for order in (slice(None), slice(None, None, -1)):
            driver, frame = evaluate_setup(
                term, cell, atoms[order, 1:], numbers[order], tags[order]
            )
            for _ in range(2):
                driver.run(frame)
                error = max(error, check(frame, np.array(pin["values"])))
        print(
            json.dumps(dict(case=case, lammps=pin["version"], max_relative=error)),
            flush=True,
        )
    assert next(rows, None) is None


def bulk(sim, trials=5):
    cells, spacing = 23, (4 / 0.055) ** (1 / 3)
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    side = cells * spacing
    lattice = np.indices((cells,) * 3).reshape(3, -1).T
    xyz = spacing * (lattice[:, None] + basis).reshape(-1, 3)
    xyz = (xyz + np.random.default_rng(20250722).normal(0, 0.15, xyz.shape)) % side
    n = len(xyz)
    potential = POTENTIALS / "Si.tersoff"
    start = perf_counter()
    term = av.Tersoff(potential.read_text(), {14: "Si"})
    driver, frame = evaluate_setup(
        term,
        (side * np.eye(3)).tolist(),
        xyz,
        np.full(n, 14),
        np.arange(1, n + 1, dtype=np.int32),
    )
    setup = perf_counter() - start
    start = perf_counter()
    sim.commands_string(f"""
clear
units metal
atom_style atomic
atom_modify sort 0 0.0
region cell block 0 {side} 0 {side} 0 {side} units box
create_box 1 cell
mass * 1
""")
    assert sim.create_atoms(n, None, [1] * n, xyz.ravel().tolist()) == n
    sim.commands_string(f"""
pair_style tersoff
pair_coeff * * "{potential}" Si
neighbor {SKIN} bin
compute pv all pressure NULL virial
thermo_style custom step pe vol c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
""")
    oracle_setup = perf_counter() - start
    before = os.getloadavg()
    times = []
    for trial in range(trials + 1):
        start = perf_counter()
        driver.run(frame)
        cpu = perf_counter() - start
        start = perf_counter()
        sim.command("run 0 post no")
        if trial:
            times.append([cpu, perf_counter() - start])
    after = os.getloadavg()
    best, baseline = map(min, zip(*times))
    print(
        json.dumps(
            dict(
                atoms=n,
                side_A=side,
                cutoff_A=term.neighbor_cutoff,
                skin_A=SKIN,
                threads=1,
                steps=0,
                atomiverse=av.__version__,
                lammps=sim.version(),
                load_before=before,
                load_after=after,
                setup_s=setup,
                oracle_setup_s=oracle_setup,
                trials=times,
                t_s=best,
                t_oracle_s=baseline,
            )
        ),
        flush=True,
    )
    print(
        json.dumps(
            dict(
                atoms=n,
                lammps=sim.version(),
                max_relative=check(frame, np.array(observables(sim))),
            )
        )
    )


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Set OMP_NUM_THREADS=1 for both engines")
    with lammps.lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        pins()
        bulk(sim)
