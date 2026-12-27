"""Run from the repository root with OMP_NUM_THREADS=1 and python -m benchmarks.compare.sw-lammps.compare."""

import json
import os
from pathlib import Path
from time import perf_counter

import atomiverse as av
import lammps
import molpy
import numpy as np
from tools.lammps_oracle.pin_radial import observables

SKIN = 0.3
POTENTIALS = Path(lammps.__file__).parent / "share/lammps/potentials"


def benchmark(sim, name, potential):
    # Displaced FCC at liquid Si number density or zinc blende GaN.
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    if name == "Si":
        cells, spacing, mapping = 23, (4 / 0.055) ** (1 / 3), "Si"
    else:
        cells, spacing, mapping = 18, 4.5, "Ga N"
        basis = np.vstack([basis, basis + 0.25])
    side = cells * spacing
    lattice = np.indices((cells,) * 3).reshape(3, -1).T
    xyz = spacing * (lattice[:, None] + basis).reshape(-1, 3)
    xyz = (xyz + np.random.default_rng(20250722).normal(0, 0.15, xyz.shape)) % side
    n = len(xyz)
    types = np.arange(n) % len(basis) // 4

    species = [14] if name == "Si" else [31, 7]
    start = perf_counter()
    sim.commands_string(f"""
clear
units metal
atom_style atomic
atom_modify sort 0 0.0
region cell block 0 {side} 0 {side} 0 {side} units box
create_box {len(species)} cell
mass * 1
""")
    if sim.create_atoms(n, None, (types + 1).tolist(), xyz.ravel().tolist()) != n:
        raise ValueError("Incomplete SW cell")
    cell_setup = perf_counter() - start
    preparation = {}
    if name == "Si":
        # Melt once with the full interaction. Gather by tag to match observables().
        start = perf_counter()
        sim.commands_string(f"""
mass 1 28.0855
pair_style sw
pair_coeff * * "{potential}" Si
neighbor {SKIN} bin
timestep 0.002
velocity all create 3000 87287 mom yes rot no dist gaussian
fix melt all nvt temp 3000 2200 0.1
run 1000 post no
unfix melt
fix liquid all nvt temp 2200 2200 0.1
compute drift all msd com yes
thermo_style custom step temp pe c_drift[4]
run 1000 post no
""")
        xyz = np.array(sim.gather_atoms("x", 1, 3)).reshape(n, 3)
        preparation = dict(
            preparation_s=perf_counter() - start,
            temperature_K=sim.get_thermo("temp"),
            msd_A2=sim.extract_compute("drift", 0, 1)[3],
        )
        sim.commands_string("unfix liquid\nuncompute drift")
    sim.command("compute pv all pressure NULL virial")
    for angular in (True, False):
        start = perf_counter()
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        frame.box = molpy.Box.cube(side)
        atoms = molpy.Block()
        for key, col in zip("xyz", xyz.T):
            atoms.insert(key, col.copy())
        atoms.insert("tag", np.arange(n, dtype=np.int32))
        atoms.insert("type_id", types.astype(np.uint64))
        atoms.insert("atomic_number", np.array(species, dtype=np.uint64)[types])
        frame["atoms"] = atoms
        sw = av.StillingerWeber(name, threebody=angular)
        driver = av.Evaluate(device="cpu", units="metal")
        driver.set_neighbor(av.NeighborList(sw.neighbor_cutoff, SKIN)).set_evaluator(sw)
        driver.build()
        setup = perf_counter() - start

        start = perf_counter()
        sim.commands_string(f"""
    pair_style sw threebody {"on" if angular else "off"}
    pair_coeff * * "{potential}" {mapping}
    neighbor {SKIN} bin
    thermo_style custom step pe vol c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
    thermo_modify norm no
    """)
        oracle_setup = cell_setup + (perf_counter() - start)
        before = os.getloadavg()
        trials = []
        for trial in range(6):
            start = perf_counter()
            driver.run(frame)
            cpu = perf_counter() - start
            start = perf_counter()
            sim.command("run 0 post no")
            oracle = perf_counter() - start
            if trial:
                trials.append([cpu, oracle])
        after = os.getloadavg()
        expected = np.array(observables(sim))
        atoms = frame["atoms"]
        forces = np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])
        actual = np.r_[
            frame.meta["energy"],
            forces[np.argsort(atoms["tag"])].ravel(),
            frame.meta["stress"],
        ]
        best, baseline = map(min, zip(*trials))
        print(
            json.dumps(
                dict(
                    **preparation,
                    name=name,
                    threebody=angular,
                    atoms=n,
                    side_A=side,
                    cutoff_A=sw.neighbor_cutoff,
                    skin_A=SKIN,
                    threads=1,
                    steps=0,
                    atomiverse=av.__version__,
                    lammps=sim.version(),
                    load_before=before,
                    load_after=after,
                    setup_s=setup,
                    oracle_setup_s=oracle_setup,
                    trials=trials,
                    t_s=best,
                    t_oracle_s=baseline,
                    energy_eV=actual[0],
                    oracle_energy_eV=expected[0],
                    max_force_error=float(abs(actual[1:-6] - expected[1:-6]).max()),
                    max_virial_error=float(abs(actual[-6:] - expected[-6:]).max()),
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0, equal_nan=False)


if __name__ == "__main__":
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Set OMP_NUM_THREADS=1 for both engines")
    with lammps.lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        for material in ("Si", "GaN"):
            benchmark(sim, material, POTENTIALS / f"{material}.sw")
