"""Alternate periodic SCC-DFTB2 calculations on diamond carbon or polar water."""

import argparse
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import atomiverse as av
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "regressions/semiempirical/dftb2"))
from dftb2_carbon import diamond_cell
from dftb2_k import DECK, method, water_cell

sys.path.insert(0, str(ROOT / "tools/tb_oracle"))
from pin_dftb2_k import BOHR, GEN_SCALE, HA, scale_gen, tagged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--executable", type=Path, required=True)
    p.add_argument("--sk-dir", type=Path, required=True)
    p.add_argument("--repeat", type=int, help="Copies per cell edge")
    p.add_argument(
        "--water", action="store_true", help="Time the polar force/stress case"
    )
    p.add_argument("--gamma", action="store_true", help="Use only Γ for water")
    p.add_argument("--atm", action="store_true", help="Add D3(BJ) and ATM to Γ water")
    args = p.parse_args()
    if args.atm and not args.gamma:
        p.error("--atm requires --water --gamma")
    if args.gamma and not args.water:
        p.error("--gamma requires --water")
    threads = int(os.environ["OMP_NUM_THREADS"])
    if int(os.environ["OPENBLAS_NUM_THREADS"]) != threads:
        p.error("Set matching OpenMP and BLAS thread counts")
    repeat = args.repeat if args.repeat is not None else (3 if args.water else 4)
    if repeat < 1:
        p.error("--repeat must be positive")
    deck = DECK if args.water else DECK.with_name("diamond.hsd")
    if args.atm:
        deck = DECK.parent.parent / "dftb2-atm/atm.hsd"
    hsd = deck.read_text().replace("PLACEHOLDER_SK_DIR", str(args.sk_dir.resolve()))
    # List one representative per inversion pair in Monkhorst-Pack order.
    if args.water:
        frame = water_cell(repeat)
        frame.meta["units_style"] = "metal"
        length = 7 * repeat
        species = "O H"
        mesh = (3, 1, 1)
        points = "-0.3333333333333333 0 0 2\n    0 0 0 1"
        weights = [2 / 3, 1 / 3]
        if args.gamma:
            mesh = (1, 1, 1)
            points = "0 0 0 1"
            weights = [1]
        hsd = re.sub(
            r"KPointsAndWeights = \{[^}]*\}",
            f"KPointsAndWeights = {{\n    {points}\n  }}",
            hsd,
        )
    else:
        frame = diamond_cell(repeat)
        length = 3.567 * repeat
        species = "C"
        mesh = (2, 2, 2)
        weights = [0.25] * 4
    block = frame["atoms"]
    n = len(block["x"])
    common = dict(
        atoms=n,
        orbitals=n * (2 if args.water else 4),
        species=species,
        parameters="mio-1-1",
        threads=threads,
        reference="DFTB+ 26.1",
        mesh=mesh,
        weights=weights,
        scc_tol=1e-11,
        max_scc=200,
        mixing=0.3,
        history=6,
        ewald_accuracy=1e-11,
        load_before=os.getloadavg(),
    )
    if args.atm:
        common.update(d3_atm=True, cutoff_bohr=40)
    print(json.dumps(common), flush=True)
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "dftb_in.hsd").write_text(hsd)
        gen = StringIO()
        print(n, f"S\n{species}", file=gen)
        for i, (z, x, y, zc) in enumerate(
            zip(*(block[key] for key in ("atomic_number", "x", "y", "z"))), 1
        ):
            print(i, 2 if z == 1 else 1, x, y, zc, file=gen)
        print("0 0 0", file=gen)
        np.savetxt(gen, np.eye(3) * length)
        geometry = gen.getvalue()
        if not args.water or args.atm:
            geometry = scale_gen(geometry, GEN_SCALE)
        (work / "geo.gen").write_text(geometry)
        for trial in range(-1, 5):
            d = method()
            d.k_mesh = mesh
            if args.atm:
                d.d3 = d.d3_atm = d.d3_periodic = True
                d.d3_cutoff = 40 * BOHR
            if args.water:
                driver = av.Evaluate(units="metal").set_evaluator(d)
                start = time.perf_counter()
                driver.run(frame)
                cpu = time.perf_counter() - start
                forces = np.column_stack(
                    [frame["atoms"][key] for key in ("fx", "fy", "fz")]
                )
            else:
                start = time.perf_counter()
                forces = d.forces(frame)
                cpu = time.perf_counter() - start
            if not np.any(forces) or (args.water and not any(d.last_stress())):
                raise RuntimeError("Missing periodic derivatives")
            start = time.perf_counter()
            output = subprocess.check_output(
                [args.executable.resolve()], cwd=work, text=True
            )
            oracle = time.perf_counter() - start
            if (
                "DFTB+ release 26.1 " not in output
                or "SCC converged" not in (work / "detailed.out").read_text()
            ):
                raise ValueError(output)
            iterations, residual = re.findall(
                r"^\s*(\d+)\s+[-+.\dE]+\s+[-+.\dE]+\s+([-+.\dE]+)\s*$", output, re.M
            )[-1]
            tag = (work / "results.tag").read_text()
            energy = tagged(tag, "mermin_energy", ())[0] * HA
            reference_force = (
                np.reshape(tagged(tag, "forces", (3, n)), (n, 3)) * HA / BOHR
            )
            derivatives = {}
            if args.water:
                reference_stress = (
                    np.reshape(tagged(tag, "stress", (3, 3)), (3, 3), order="F")
                    * HA
                    / BOHR**3
                )
                stress = np.asarray(d.last_stress())[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
                derivatives["max_stress_error_eV_A3"] = np.max(
                    abs(stress - reference_stress)
                )
            if trial >= 0:
                samples.append((cpu, oracle))
            print(
                json.dumps(
                    dict(
                        trial=trial,
                        atoms=n,
                        reference=common["reference"],
                        t_s=cpu,
                        t_oracle_s=oracle,
                        iterations=d.last_scc_iterations(),
                        oracle_iterations=int(iterations),
                        residual=d.last_scc_residual(),
                        oracle_residual=float(residual),
                        energy_eV=d.last_energy(),
                        oracle_eV=energy,
                        max_force_error_eV_A=np.max(abs(forces - reference_force)),
                        **derivatives,
                    )
                ),
                flush=True,
            )
            if args.atm and trial == 0 and max(cpu, oracle) > 3 * min(cpu, oracle):
                break
    cpu, oracle = np.min(samples, axis=0)
    speed = (
        f"{oracle / cpu:.2f}x faster than"
        if oracle >= cpu
        else f"{cpu / oracle:.2f}x slower than"
    )
    print(
        json.dumps(
            dict(
                **common,
                load_after=os.getloadavg(),
                t_s=cpu,
                t_oracle_s=oracle,
                speed=speed + " DFTB+ 26.1",
            )
        )
    )


if __name__ == "__main__":
    main()
