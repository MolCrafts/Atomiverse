"""Time a doubled silicon cell with two NC providers and analytic derivatives.

Run with --engine cpu or --engine qe, matching OMP_NUM_THREADS and
OPENBLAS_NUM_THREADS between processes. Put pw.x on PATH for QE.
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3] / "regressions/pw"
pseudo = root / "nc-f-projectors"
deck = (root / "same-element-species/qe/original.in").read_text()
header, positions = deck.split("ATOMIC_POSITIONS bohr\n")
rows = [line.split() for line in positions.split("K_POINTS")[0].splitlines()]
xyz = np.array([row[1:] for row in rows], dtype=float)
xyz = np.vstack((xyz, xyz + [0, 0, 10.26]))
labels = [row[0] for row in rows] * 2
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--engine", choices=("cpu", "qe"), required=True)
engine = parser.parse_args().engine

if engine == "qe":
    header = (
        header.replace("../../nc-f-projectors/", str(pseudo) + "/")
        .replace("nat=8", "nat=16")
        .replace("nbnd=16", "nbnd=32")
        .replace("nr3=36", "nr3=72")
        .replace("0 0 10.26", "0 0 20.52")
    )
    atoms = "".join(
        f"{label} {x:.8f} {y:.8f} {z:.8f}\n" for label, (x, y, z) in zip(labels, xyz)
    )
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "si.in").write_text(
            header + "ATOMIC_POSITIONS bohr\n" + atoms + "K_POINTS gamma\n"
        )
        start = time.perf_counter()
        out = subprocess.check_output(["pw.x", "-in", "si.in"], cwd=tmp, text=True)
        elapsed = time.perf_counter() - start
    iterations = int(re.search(r"convergence has been achieved in\s+(\d+)", out)[1])
    energy = float(re.search(r"!\s+total energy\s+=\s+(\S+)", out)[1]) / 2
    version = re.search(r"Program PWSCF\s+(\S+)", out)[1]
else:
    import molpy
    from atomiverse.pw import PW, UpfPseudopotential

    bohr = 0.529177210903
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(
        molpy.core.Cell.matrix((np.diag([10.26, 10.26, 20.52]) * bohr).tolist())
    )
    block = molpy.Block()
    for axis, values in zip("xyz", xyz.T):
        block.insert(axis, values * bohr)
    block.insert("atomic_number", np.full(len(labels), 14, dtype=np.uint32))
    block.insert(
        "pw_species",
        np.array([int(label[2:]) - 1 for label in labels], dtype=np.uint64),
    )
    frame["atoms"] = block
    start = time.perf_counter()
    pw = PW(
        potentials=[
            UpfPseudopotential(str(pseudo / p)) for p in ("Si-f.upf", "Si-no-f.upf")
        ],
        ecut_ry=26,
        k_mesh=1,
        xc="PBE",
        rounded_pw92=True,
    )
    pw.fft_grid = [36, 36, 72]
    pw.tol = 1e-12
    pw.mix_beta = 0.5
    pw.max_iter = 200
    pw.forces(frame)
    pw.stress(frame)
    elapsed = time.perf_counter() - start
    if not pw.last_result.converged:
        raise RuntimeError("PW did not converge")
    energy = pw.last_result.energy_ha
    iterations = pw.last_result.iterations
    version = "Atomiverse"

print(
    json.dumps(
        {
            "engine": engine,
            "version": version,
            "atoms": len(labels),
            "iterations": iterations,
            "energy_ha": energy,
            "t_s": elapsed,
            "threads": os.getenv("OMP_NUM_THREADS"),
            "blas": os.getenv("OPENBLAS_NUM_THREADS"),
            "tol": 1e-12,
            "mixing": 0.5,
        }
    )
)
