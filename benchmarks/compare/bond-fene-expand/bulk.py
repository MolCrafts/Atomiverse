"""Alternate single-thread public NVE runs with LAMMPS on perturbed bead chains."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from lammps import lammps
from replay import chain_frame
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import FeneExpand
from atomiverse.potentials.pair import LJCut

SIDE = 37
N = SIDE**3
EDGE = (N / 0.85) ** (1 / 3)
CUTOFF = 2 ** (1 / 6)
STEPS = 100
DT = 0.001


def measure(data, xyz, starts, with_pairs):
    sim = lammps(cmdargs=["-screen", "none", "-log", "none"])
    assert sim.version() == 20250722
    pair = f"lj/cut {CUTOFF}" if with_pairs else f"zero {CUTOFF}"
    coeff = "1 1" if with_pairs else ""
    sim.commands_string(f"""
units lj
atom_style bond
special_bonds fene
read_data {data}
bond_style fene/expand
bond_coeff 1 30 1.5 1 1 0.1
pair_style {pair}
pair_coeff * * {coeff}
pair_modify shift yes
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 2.0
fix integrate all nve
timestep {DT}
compute pv all pressure NULL virial
thermo 1
thermo_style custom step pe c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
""")
    driver = MD(device="cpu", units="lj")
    driver.set_integrator(VelocityVerlet(DT))
    driver.set_neighbor(NeighborList(CUTOFF, 0.3))
    driver.set_evaluator(FeneExpand([30], [1.5], [1], [1], [0.1]))
    if with_pairs:
        driver.set_evaluator(LJCut(1, 1, CUTOFF, s12=0))
    driver.enable_profiling("off")
    driver.set_thermo(1)
    frame = chain_frame(xyz, EDGE, starts)
    start = perf_counter()
    driver.run(frame, STEPS)
    cpu = perf_counter() - start
    start = perf_counter()
    sim.command(f"run {STEPS} post no")
    oracle = perf_counter() - start
    pressure = sim.extract_compute("pv", 0, 1)
    ref = np.array([sim.get_thermo("pe"), *(pressure[i] * EDGE**3 for i in range(6))])
    sim.close()
    actual = np.r_[frame.meta["energy"], frame.meta["stress"]]
    np.testing.assert_allclose(actual, ref, rtol=1e-8, atol=0)
    return dict(
        pairs=with_pairs,
        lammps=20250722,
        atoms=N,
        steps=STEPS,
        threads=1,
        dt=DT,
        t_s=cpu,
        t_oracle_s=oracle,
        final=actual.tolist(),
        reference=ref.tolist(),
    )


def main():
    assert os.environ["OMP_NUM_THREADS"] == "1"
    grid = np.indices((SIDE,) * 3).reshape(3, -1).T
    xyz = (grid + 0.5) * (EDGE / SIDE) + np.random.default_rng(42).uniform(
        -0.01, 0.01, (N, 3)
    )
    starts = np.flatnonzero(grid[:, 2] < SIDE - 1).astype(np.uint64)
    with TemporaryDirectory() as tmp:
        data = Path(tmp) / "chains.data"
        with data.open("w") as stream:
            print(
                f"Bead chains\n\n{N} atoms\n{len(starts)} bonds\n1 atom types\n1 bond types\n",
                file=stream,
            )
            for axis in "xyz":
                print(f"0 {EDGE} {axis}lo {axis}hi", file=stream)
            print("\nMasses\n\n1 1\n\nAtoms # bond\n", file=stream)
            for i, (x, y, z) in enumerate(xyz):
                print(i + 1, i // SIDE + 1, 1, x, y, z, file=stream)
            print("\nBonds\n", file=stream)
            for j, i in enumerate(starts.tolist()):
                print(j + 1, 1, i + 1, i + 2, file=stream)
        for pairs in (True, False):
            measure(data, xyz, starts, pairs)
            print(json.dumps(dict(before=os.getloadavg(), pairs=pairs)), flush=True)
            for _ in range(5):
                print(json.dumps(measure(data, xyz, starts, pairs)), flush=True)
            print(json.dumps(dict(after=os.getloadavg(), pairs=pairs)), flush=True)


if __name__ == "__main__":
    main()
