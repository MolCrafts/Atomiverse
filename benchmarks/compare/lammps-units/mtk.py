"""Replay the archived FixNH samples or time a shared liquid with --bulk."""

import argparse
import json
import os
import tempfile
from itertools import product
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np
from atomiverse.recorder import MrecRecorder
from molpy.io.mrec import MrecReader

HERE = Path(__file__).resolve().parent
PIN = HERE.parents[2] / "regressions/md/npt/mtk.jsonl"


def lj_system(x, v, length, integrator):
    atoms = molpy.Block()
    for prefix, values in (("", x), ("v", v)):
        for axis, column in zip("xyz", values.T):
            atoms.insert(prefix + axis, column.copy())
    atoms.insert("mass", np.ones(len(x)))
    atoms.insert("type_id", np.ones(len(x), dtype=np.uint32))
    atoms.insert("tag", np.arange(len(x), dtype=np.int32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(length)
    frame["atoms"] = atoms
    sim = av.MD(device="cpu", units="lj")
    sim.set_integrator(integrator)
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1.0, 1.0, 2.5, energy_shift=False))
    return sim, frame


def state(frame, ids):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order] + 1, ids)
    return np.stack([atoms[p + a] for p in ("", "v", "f") for a in "xyz"], axis=1)[
        order
    ]


def pressure(frame):
    w = np.asarray(frame.meta["stress"]) + np.asarray(frame.meta["stress_kinetic"])
    return w / frame.box.volume()


def errors(frame, row):
    lo, hi = np.array(row["bounds"])
    lengths = hi - lo
    xyz, v, f = np.split(state(frame, row["ids"]), 3, axis=1)
    dx = xyz - (np.reshape(row["x"], (-1, 3)) - lo)
    dx -= lengths * np.rint(dx / lengths)
    pe, ke = frame.meta["energy"], frame.meta["kinetic"]
    # At setup there is no chain or strain-rate energy. FixNH adds a constant
    # strain energy for the frozen y axis in the xz deck (compute_strain_energy).
    extended = frame.meta["conserved"] if row["step"] else pe + ke
    strain = -0.5 * 0.005 * 6**3 if row["axes"] == "xz" else 0.0
    if strain:
        np.testing.assert_allclose(row["nh"][-1], strain, atol=1e-14, rtol=0)
    econserve = row["econserve"]
    if row["axes"] == "iso":
        # FixNH drives the barostat chain with 1 kT but counts 3 kT in its
        # energy; compute_vector gives the term with 1 kT.
        econserve -= 2 * row["nh"][4 * row["mt"] + 2 * row["mp"] + 4]
    result = {"position": np.max(abs(dx))}
    for key, actual, ref in [
        ("velocity", v.ravel(), row["v"]),
        ("force", f.ravel(), row["f"]),
        ("length", frame.box.lengths, lengths),
        ("volume", frame.box.volume(), row["vol"]),
        (
            "pressure",
            pressure(frame),
            [row[k] for k in "pxx pyy pzz pxy pxz pyz".split()],
        ),
        ("temperature", 2 * ke / 9, row["temp"]),
        ("pe", pe, row["pe"]),
        ("ke", ke, row["ke"]),
        ("total", pe + ke, row["etotal"]),
        ("extended", extended + strain, econserve),
    ]:
        with np.errstate(divide="raise", invalid="raise"):
            result[key] = np.max(abs((np.asarray(actual) - ref) / ref))
    if not np.isfinite(list(result.values())).all():
        raise ValueError(result)
    return result


def replay():
    rows = [json.loads(line) for line in PIN.read_text().splitlines()]
    assert len(rows) == 168
    worst = {}
    for axes, mt, mp in product(("iso", "xz"), (1, 3), (1, 3)):
        samples = [r for r in rows if (r["axes"], r["mt"], r["mp"]) == (axes, mt, mp)]
        assert [r["step"] for r in samples] == list(range(21))
        assert all(r["version"] == 20250722 for r in samples)
        initial = samples[0]
        for steps in (range(21), [1], [20]):
            sim, frame = lj_system(
                np.reshape(initial["x"], (-1, 3)),
                np.reshape(initial["v"], (-1, 3)),
                6.0,
                av.NoseHooverNH(
                    1.0,
                    0.05,
                    0.005,
                    0.1,
                    0.002,
                    mtchain=mt,
                    mpchain=mp,
                    couple_axis=(True, axes == "iso", True),
                ),
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "steps.mrec"
                sim.set_record(MrecRecorder(str(path), 1))
                previous = 0
                for step in steps:
                    sim.run(frame, step - previous)
                    previous = step
                    diff = errors(frame, samples[step])
                    if max(diff.values()) > 1e-8:
                        raise AssertionError((axes, mt, mp, step, diff))
                    for key, value in diff.items():
                        worst[key] = max(worst.get(key, 0.0), value)
                del sim
                with MrecReader(path) as reader:
                    assert list(reader.step) == list(range(previous + 1))
            if (mt, mp) in ((1, 3), (3, 1)) and len(steps) > 1:
                # Hold the (3,3) oracle fixed and change just one client chain.
                reference = next(
                    r
                    for r in rows
                    if (r["axes"], r["mt"], r["mp"], r["step"]) == (axes, 3, 3, 20)
                )
                miss = errors(frame, reference)["force"]
                assert miss > 1e-8
                print(
                    json.dumps(
                        dict(
                            version=20250722,
                            axes=axes,
                            step=20,
                            reference=[3, 3],
                            actual=[mt, mp],
                            rejected_force_error=miss,
                        )
                    ),
                    flush=True,
                )
    print(
        json.dumps(dict(version=20250722, samples=len(rows), maximum=worst)), flush=True
    )


def metal():
    data = HERE / "data/metal"
    source = molpy.io.read_lammps_data((data / "data.lmp").read_bytes())
    frame = molpy.Frame()
    frame.box = source.box
    atoms = molpy.Block()
    for key in ("x", "y", "z", "vx", "vy", "vz", "charge", "mass", "type_id"):
        atoms.insert(key, np.asarray(source["atoms"][key]).copy())
    atoms.insert("tag", np.asarray(source["atoms"]["id"], dtype=np.int32) - 1)
    frame["atoms"] = atoms
    frame.meta["units_style"] = "metal"
    sim = av.MD(device="cpu", units="metal")
    sim.set_integrator(av.NoseHooverNH(1000.0, 0.2, 1.0, 2.0, 0.002))
    sim.set_neighbor(av.NeighborList(5.5, 2.0))
    coeffs = []
    for line in (data / "system.ff").read_text().splitlines():
        if line.startswith("pair_coeff"):
            _, i, j, eps, sigma = line.split()
            coeffs.append(av.LJTypeCoeff(int(i), int(j), float(eps), float(sigma)))
    pair = av.PairLJCutCoulLong(coeffs, 0.59233, 5.5)
    pair.set_energy_shift(False)
    sim.set_evaluator(pair)
    sim.set_evaluator(av.KSpacePPPM(0.59233, mesh=(24, 24, 24), order=5))
    sim.run(frame, 100)
    dump = np.loadtxt(data / "ref.npt.dump", skiprows=9)
    th = np.genfromtxt(data / "ref.npt.thermo", names=True)
    last = th[-1]
    xyz, v, f = np.split(state(frame, dump[:, 0]), 3, axis=1)
    lo = np.loadtxt(data / "ref.npt.dump", skiprows=5, max_rows=3)[:, 0]
    dx = xyz - (dump[:, 2:5] - lo)
    lengths = np.asarray(frame.box.lengths)
    dx -= lengths * np.rint(dx / lengths)
    state_error = np.max(
        [
            np.max(abs(dx)),
            np.max(abs(v - dump[:, 5:8])) / np.max(abs(dump[:, 5:8])),
            np.max(abs(f - dump[:, 8:])) / np.max(abs(dump[:, 8:])),
        ]
    )
    scale = abs(last["PotEng"]) + abs(last["KinEng"])
    energy = np.max(
        [
            abs(frame.meta[k] - reference) / scale
            for k, reference in (
                ("energy", last["PotEng"]),
                ("kinetic", last["KinEng"]),
                # See errors() for the two extra kT of the barostat chain.
                ("conserved", last["Econserve"] - 2 * last["v_chain"]),
            )
        ]
    )
    press = abs(np.mean(pressure(frame)[:3]) * 1.602176634e6 - last["Press"]) / max(
        abs(th["Press"])
    )
    volume = abs(frame.box.volume() - last["Volume"]) / abs(
        last["Volume"] - th[0]["Volume"]
    )
    print(
        json.dumps(
            dict(
                version=20250722,
                metal_atoms=64,
                state=state_error,
                energy=energy,
                pressure=press,
                volume=volume,
            )
        )
    )
    assert state_error < 5e-6 and energy < 1e-6 and press < 1e-5 and volume < 1e-5


def bulk():
    from lammps import lammps

    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise ValueError("Set OMP_NUM_THREADS=1 for single-rank LAMMPS timing")
    sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
    assert sim.version() == 20250722
    print(
        json.dumps(
            dict(
                load_before=os.getloadavg(),
                threads=1,
                equilibration=500,
                density=0.8,
                temperature=1.5,
                pressure=3.0,
                dt=0.005,
                tau_T=0.2,
                tau_P=2.0,
                lammps=sim.version(),
                atomiverse=av.__version__,
            )
        ),
        flush=True,
    )
    forces = """mass 1 1
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
pair_modify shift no
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep 0.005"""
    sim.cmd.units("lj")
    sim.cmd.atom_style("atomic")
    sim.cmd.lattice("fcc", 0.9)
    sim.cmd.region("cell", "block", 0, 24, 0, 24, 0, 24)
    sim.cmd.create_box(1, "cell")
    sim.cmd.create_atoms(1, "box")
    sim.cmd.delete_atoms("random", "count", 6144, "yes", "all", "NULL", 94173)
    sim.commands_string(f"""
{forces}
velocity all create 1.5 45131 mom yes
fix eq all nvt temp 1.5 1.5 0.2
thermo 0
run 500 post no
unfix eq
""")
    n = sim.get_natoms()
    assert n == 49_152
    length = sim.extract_box()[1][0]
    x, v = (sim.gather_atoms(key, 1, 3) for key in ("x", "v"))
    steps = 100
    cpu, oracle = [], []
    for i in range(5):
        md, frame = lj_system(
            np.ctypeslib.as_array(x).reshape(n, 3),
            np.ctypeslib.as_array(v).reshape(n, 3),
            length,
            av.NoseHooverNH(1.5, 0.2, 3.0, 2.0, 0.005, mtchain=3, mpchain=3),
        )
        md.run(frame, 10)
        start = perf_counter()
        md.run(frame, steps)
        cpu.append(perf_counter() - start)
        sim.commands_string(f"""
clear
units lj
atom_style atomic
region cell block 0 {length} 0 {length} 0 {length}
create_box 1 cell
""")
        created = sim.create_atoms(n, None, [1] * n, x, v)
        assert created == n
        sim.commands_string(f"""
{forces}
fix nh all npt temp 1.5 1.5 0.2 iso 3 3 2 tchain 3 pchain 3 fixedpoint 0 0 0 mtk yes
thermo_style custom step temp pe ke press vol
thermo_modify norm no
thermo 0
run 10 post no
""")
        start = perf_counter()
        sim.command(f"run {steps} pre no post no")
        oracle.append(perf_counter() - start)
        np.testing.assert_allclose(
            [
                frame.meta["energy"],
                frame.meta["kinetic"],
                frame.box.volume(),
                pressure(frame)[:3].mean(),
            ],
            [sim.get_thermo(k) for k in ("pe", "ke", "vol", "press")],
            rtol=1e-8,
            atol=0,
        )
        print(
            json.dumps(
                dict(
                    atoms=n,
                    trial=i,
                    warmup=10,
                    steps=steps,
                    t_s=cpu[-1],
                    t_oracle_s=oracle[-1],
                    lammps=sim.version(),
                    atomiverse=av.__version__,
                )
            ),
            flush=True,
        )
    print(
        json.dumps(
            dict(
                atoms=n,
                load_after=os.getloadavg(),
                t_s=min(cpu),
                t_oracle_s=min(oracle),
                lammps=sim.version(),
                atomiverse=av.__version__,
            )
        )
    )
    sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", action="store_true")
    args = parser.parse_args()
    if args.bulk:
        bulk()
    else:
        replay()
        metal()
