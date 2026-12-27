"""Check public Gamma UKS against CP2K or time a replicated H3 force call."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import molpy
import numpy as np
from atomiverse import gpw

from benchmarks.framework.comparison import compare_values
from benchmarks.periodic.bench_gpw import SPEC
from benchmarks.periodic.cases import ROOT
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV


def solve(row, repeats, forces, *, residual_tol=1e-5):
    model, system = row.model, row.systems[0]
    cell = np.diag(model["cell_vectors_angstrom"])
    copies = repeats**3
    xyz = np.vstack(
        [
            system.positions_angstrom + cell * offset
            for offset in np.ndindex((repeats,) * 3)
        ]
    )
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.ortho((cell * repeats).tolist())
    atoms = molpy.Block()
    atoms.insert(
        "atomic_number", np.tile(system.atomic_numbers, copies).astype(np.uint32)
    )
    atoms.insert("mass", np.tile(model["atomic_masses_amu"], copies))
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    settings = {k: model[k] for k in ("tol", "max_iter", "diis_depth", "eps_default")}
    settings.update(
        n_alpha=2 * copies,
        n_beta=copies,
        local_pp_on_grid=True,
        residual_tol=residual_tol,
    )
    start = time.perf_counter()
    method = gpw.GpwDft(
        [gpw.Kind(1, model["basis"], model["pseudopotential"])],
        model["cutoff_ry"],
        model["xc"],
        **settings,
    )
    method.build(frame)
    if forces:
        f = method.forces(frame)
        result = method.last_result
    else:
        result = method.run(frame)
    elapsed = time.perf_counter() - start
    if not result.converged:
        raise RuntimeError(f"{row.id} failed to converge")
    np.testing.assert_allclose(
        frame.meta["energy"], result.e_total * HARTREE_IN_EV, atol=1e-10, rtol=0
    )
    data = {
        "settings": settings,
        "seconds": elapsed,
        "iterations": result.iters,
        "energy_hartree": result.e_total,
        "spin": result.mulliken_spin,
    }
    if forces:
        published = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        np.testing.assert_array_equal(published, f)
        data["forces_hartree_per_bohr"] = (
            f * BOHR_IN_ANGSTROM / HARTREE_IN_EV
        ).tolist()
    return data


def timing(row, repeats, cp2k, runs):
    copies = repeats**3
    deck = (ROOT / row.model["oracle_input"]).read_text()
    deck = re.sub(r"^\s*&?(?:END )?STRESS_TENSOR.*$", "", deck, flags=re.MULTILINE)
    deck = deck.replace("MULTIPLICITY 2", f"MULTIPLICITY {copies + 1}").replace(
        "MAX_SCF 200", "MAX_SCF 100"
    )
    deck = deck.replace("FILE_NAME ../", "FILE_NAME ")
    keyword = f"MULTIPLE_UNIT_CELL {repeats} {repeats} {repeats}"
    deck = deck.replace("&END CELL", keyword + "\n  &END CELL")
    deck = deck.replace(
        "&END SUBSYS", f"&TOPOLOGY\n   {keyword}\n  &END TOPOLOGY\n &END SUBSYS"
    )
    for _ in range(runs):
        load_before = os.getloadavg()
        cpu = solve(row, repeats, True, residual_tol=row.model["tol"])
        np.testing.assert_allclose(sum(cpu.pop("spin")), copies, atol=1e-8, rtol=0)
        np.asarray_chkfinite(cpu.pop("forces_hartree_per_bohr"))
        with TemporaryDirectory() as cwd:
            Path(cwd, "input.inp").write_text(deck)
            start = time.perf_counter()
            output = subprocess.check_output(
                [cp2k, "-i", "input.inp"], cwd=cwd, text=True
            )
            elapsed = time.perf_counter() - start
        steps = re.findall(r"SCF run converged in\s+(\d+)", output)
        if len(steps) != 1 or "PROGRAM ENDED AT" not in output:
            raise RuntimeError(output[-2000:])
        counts = re.findall(r"Number of electrons:\s+(\d+)", output)
        if list(map(int, counts)) != [2 * copies, copies]:
            raise ValueError(f"Unexpected CP2K populations {counts}")
        print(
            json.dumps(
                {
                    "atoms": 3 * copies,
                    "threads": os.environ["OMP_NUM_THREADS"],
                    "load_before": load_before,
                    "load": os.getloadavg(),
                    "cpu": cpu,
                    "cp2k_seconds": elapsed,
                    "cp2k_steps": int(steps[0]),
                    "cp2k": [
                        line.strip()
                        for line in output.splitlines()
                        if any(
                            key in line
                            for key in (
                                "version string:",
                                "Number of electrons:",
                                "ENERGY|",
                                "Points:",
                                "Number of orbital functions:",
                                "eps_scf:",
                            )
                        )
                    ],
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cp2k", help="time PBE against this executable instead of checking pins"
    )
    parser.add_argument("--repeat-cell", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1 or args.repeat_cell < 1:
        parser.error("runs and repeat-cell must be positive")
    rows = {row.id: row for row in SPEC.rows if row.id.startswith("gpw.h3-uks.")}
    if args.cp2k:
        timing(rows["gpw.h3-uks.pbe"], args.repeat_cell, args.cp2k, args.runs)
        return 0
    pins = json.loads(
        (ROOT / "regressions/gpw/pbe-family/cp2k_uks_levels.json").read_text()
    )
    if rows.keys() != pins.keys() or len(rows) != 4:
        raise ValueError("Expected four matched Gamma UKS cases")
    failed = False
    for name, row in rows.items():
        pin = pins[name]
        if row.model["oracle_input_sha256"] != pin["original_input_sha256"]:
            raise ValueError(f"{name}: CP2K input changed")
        record = {"case": name, "cp2k": pin["engine_version"]}
        for call in ("run", "forces"):
            data = solve(row, 1, call == "forces")
            required = ["energy_hartree"]
            if call == "forces":
                required.append("forces_hartree_per_bohr")
            tolerances = {c.observable: c.atol for c in row.checks}
            checks = {
                key: compare_values(data[key], pin[key], tolerances[key], 0)
                for key in required
            }
            checks["spin"] = compare_values(sum(data["spin"]), 1, 1e-8, 0)
            failed |= any(not check["pass"] for check in checks.values())
            record[call] = dict(**data, checks=checks)
        print(json.dumps(record), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
