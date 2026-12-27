"""Alternate fresh IPEA gradient calls on the nddo_water::water_cluster grid."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import molpy
import numpy as np

import atomiverse as atv
from tools.tb_oracle.pin_ipea import staged_ipea


def point(frame, device):
    method = atv.IPEA(device=device)
    method.with_forces = True
    start = perf_counter()
    atv.single_point(frame, method, device=device)
    elapsed = perf_counter() - start
    return dict(
        program=device,
        seconds=elapsed,
        energy_eV=frame.meta["energy"],
        iterations=method.last_scc_iterations(),
        max_shell_tol=method.scc_tol,
        residual=method.last_scc_residual(),
    )


def reference(directory, parameters):
    start = perf_counter()
    output = subprocess.run(
        [
            "xtb",
            "mol.xyz",
            "--gfn",
            "1",
            "--etemp",
            "0",
            "--acc",
            "0.01",
            "--iterations",
            "250",
            "--grad",
            "--norestart",
        ],
        env=dict(os.environ, XTBPATH=parameters),
        cwd=directory,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout
    elapsed = perf_counter() - start
    return dict(
        program=re.search(r"xtb version \S+", output)[0],
        seconds=elapsed,
        energy_eV=float(re.search(r"TOTAL ENERGY\s+(\S+) Eh", output)[1])
        * 27.211386245988,
        iterations=int(
            re.search(r"convergence criteria satisfied after\s+(\d+)", output)[1]
        ),
        rms_tol=2e-7,
        energy_tol_Eh=1e-8,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    other = parser.add_mutually_exclusive_group(required=True)
    other.add_argument("--parameters", type=Path, help="xtb 6.8.0 param_ipea-xtb.txt")
    other.add_argument("--cuda", action="store_true")
    parser.add_argument("--waters", type=int, default=64)
    args = parser.parse_args()
    grid = np.arange(args.waters)
    shifts = 4 * np.column_stack((grid % 4, grid // 4 % 4, grid // 16))
    xyz = (
        shifts[:, None, :] + np.array([[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0.1]])
    ).reshape(-1, 3)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(float(xyz.max() + 20))
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([8, 1, 1], np.uint32), args.waters))
    for key, column in zip("xyz", xyz.T):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    with tempfile.TemporaryDirectory() as tmp:
        if args.parameters:
            Path(tmp, "mol.xyz").write_text(
                f"{len(xyz)}\n\n"
                + "".join(
                    f"{symbol} {x} {y} {z}\n"
                    for symbol, (x, y, z) in zip("OHH" * args.waters, xyz)
                )
            )
        for _ in range(5):
            cpu = point(frame, "cpu")
            if args.cuda:
                result = point(frame, "cuda")
            else:
                with staged_ipea(args.parameters) as parameters:
                    result = reference(tmp, parameters)
            print(
                json.dumps(
                    dict(atoms=len(xyz), load=os.getloadavg(), cpu=cpu, other=result)
                ),
                flush=True,
            )
