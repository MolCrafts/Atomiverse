"""Cold fixed-geometry solve on the distorted lattice of perf/md/qeq_bulk.h."""

import json
import os
import time
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

from check import stationarity

DECK = (
    Path(__file__).resolve().parents[3]
    / "tools/metalwalls_oracle/inputs/lammps/qeq-fluctuating-charge"
)
SIDE = 36
N = SIDE**3
SPACING = np.cbrt(1 / 0.8)
BOX = SIDE * SPACING
i = np.arange(N)
grid = np.column_stack((i % SIDE, i // SIDE % SIDE, i // SIDE**2))
types = 1 + grid.sum(axis=1) % 2
xyz = 0.5 + grid * SPACING
xyz[:, 0] += 0.04 * np.sin(i)


def population(device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(BOX)
    atoms = molpy.Block()
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("type_id", types.astype(np.uint64))
    atoms.insert("charge", np.zeros(N))
    frame["atoms"] = atoms
    model = av.QEq(2.5, device=device).set_type(1, -2, 64).set_type(2, 2, 64)
    start = time.perf_counter()
    model.run(frame, units="lj")
    elapsed = time.perf_counter() - start
    return (
        elapsed,
        np.asarray(frame["atoms"]["charge"]),
        model.pcg_iterations,
        model.qeq_energy,
    )


def oracle():
    from lammps import lammps

    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError("Expected LAMMPS 20250722")
        sim.commands_string(f"""
units lj
atom_style charge
region cell block 0 {BOX} 0 {BOX} 0 {BOX}
create_box 2 cell
mass * 1
pair_style zero 2.5
pair_coeff * *
neighbor 0.3 bin
""")
        if sim.create_atoms(N, None, types.tolist(), xyz.ravel().tolist()) != N:
            raise RuntimeError("Incomplete LAMMPS lattice")
        sim.command(f'fix q all qeq/point 1 2.5 1.25e-14 500 "{DECK / "bulk.qeq"}"')
        start = time.perf_counter()
        sim.command("run 0 post no")
        elapsed = time.perf_counter() - start
        return (
            elapsed,
            np.array(sim.gather_atoms("q", 1, 1)),
            sim.extract_fix("q", 0, 0),
        )


def residual(q):
    # A displacement of three lattice spacings exceeds even cutoff + 0.08.
    hq = 64 * q
    indices = i.reshape((SIDE,) * 3)
    for offset in np.ndindex(5, 5, 5):
        if offset == (2, 2, 2):
            continue
        j = np.roll(indices, np.subtract(offset, 2), axis=(0, 1, 2)).ravel()
        delta = xyz - xyz[j]
        delta -= BOX * np.rint(delta / BOX)
        r = np.linalg.norm(delta, axis=1)
        hq += np.where(r <= 2.5, q[j] / r, 0)
    return stationarity(4 * types - 6, hq)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                load_before=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
                relative_tol=1e-13,
                lammps_tol=1.25e-14,
                maxiter=500,
            )
        )
    )
    for _ in range(5):
        elapsed, q, iterations, energy = population("cpu")
        reference_time, reference, matvecs = oracle()
        for name, seconds, population, counts in [
            ("cpu", elapsed, q, dict(pcg_iterations=iterations, energy=energy)),
            ("LAMMPS 20250722", reference_time, reference, dict(mean_matvecs=matvecs)),
        ]:
            net = population.sum()
            print(
                json.dumps(
                    dict(
                        name=name,
                        n=N,
                        t_s=seconds,
                        net=net,
                        residual=residual(population),
                        **counts,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            np.testing.assert_allclose(net, 0, atol=1e-12)
        np.testing.assert_allclose(q, reference, rtol=1e-9)
        print(
            json.dumps(
                dict(
                    max_relative_charge_error=np.max(
                        np.abs((q - reference) / reference)
                    )
                )
            )
        )
    print(json.dumps(dict(load_after=os.getloadavg())))
