"""Print external PySCF -> HORTON -> libMBD isolated molecular TS pins."""

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def evaluate(task):
    symbols, xyz = task
    mol = pyscf.gto.M(
        atom=list(zip(symbols, xyz)), unit="Bohr", basis="sto-3g", verbose=0
    )
    mf = mol.RHF().run(max_cycle=150, conv_tol=1e-13, direct_scf=False)
    if not mf.converged:
        raise RuntimeError("RHF failed")
    grid = pyscf.dft.gen_grid.Grids(mol).set(level=3).build()
    ni = pyscf.dft.numint
    rho = ni.eval_rho(mol, ni.eval_ao(mol, grid.coords), mf.make_rdm1())
    part = h.HirshfeldWPart(
        mol.atom_coords(),
        mol.atom_charges().astype(int),
        mol.atom_charges().astype(float),
        h.IntGrid(grid.coords, grid.weights),
        rho,
        db,
        local=False,
        lmax=3,
    )
    part.do_dispersion()
    volumes = part["volume_ratios"].tolist()
    deck = [str(len(symbols))]
    for sym, pos, v in zip(symbols, xyz, volumes):
        deck.append(" ".join(map(str, [sym, *pos, v])))
    lines = subprocess.check_output(
        [client], input="\n".join(deck) + "\n", text=True
    ).splitlines()
    rows = np.array([line.split() for line in lines[2:]], float)
    if rows.shape != (len(symbols), 7) or not lines[0].startswith("libMBD "):
        raise ValueError("Incomplete libMBD result")
    return {
        "libmbd": lines[0],
        "energy": float(lines[1]),
        "volume": volumes,
        "scaled": rows[:, :3].tolist(),
        "adjoint": rows[:, 3].tolist(),
        "fixed_force": rows[:, 4:].tolist(),
        "points": grid.size,
    }


def pin(path, pool, steps):
    data = path.read_text().splitlines()
    symbols, *coords = zip(*(line.split() for line in data[2:]))
    xyz = np.array(coords, float).T.copy()
    if len(symbols) != int(data[0]):
        raise ValueError(path)
    base = evaluate((symbols, xyz))
    shifts = sorted({i * s for s in steps for i in (-2, -1, 1, 2)})
    tasks = []
    for step in shifts:
        for j in range(xyz.size):
            displaced = xyz.copy()
            displaced.flat[j] += step
            tasks.append((symbols, displaced))
    energies = np.array([r["energy"] for r in pool.map(evaluate, tasks)]).reshape(
        len(shifts), -1
    )

    def force(s):
        a, b, c, d = (energies[shifts.index(k * s)] for k in (-2, -1, 1, 2))
        return ((d - 8 * c + 8 * b - a) / (12 * s)).reshape(xyz.shape)

    coarse, fine = map(force, steps)
    delta = float(np.max(abs(coarse - fine)))
    if not delta < 1e-8:
        raise RuntimeError(f"unstable derivative {delta}")
    return dict(
        case=path.stem,
        **base,
        steps=steps,
        shifts=shifts,
        energies=energies.tolist(),
        coarse=coarse.tolist(),
        force=fine.tolist(),
        delta=delta,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horton-python")
    parser.add_argument("--mbd-prefix", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--steps-bohr", type=float, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coarse_step, fine_step = args.steps_bohr
    if not coarse_step > fine_step > 0 or coarse_step != 2 * fine_step:
        parser.error("Supply positive steps h and h/2")
    if args.horton_python:
        os.execvp(
            args.horton_python,
            [
                args.horton_python,
                sys.argv[0],
                "--mbd-prefix",
                args.mbd_prefix,
                "--inputs",
                str(args.inputs),
                "--steps-bohr",
                str(coarse_step),
                str(fine_step),
                "--output",
                str(args.output),
            ],
        )
    import horton as h
    import numpy as np
    import pyscf.dft

    h.log.set_level(0)
    np.random.seed(0)
    species = [1, 6, 8]
    db = h.ProAtomDB.from_refatoms(species, 0, 0, agspec="fine")
    hashes = {}
    atoms = {}
    for z in species:
        (file,) = map(Path, h.context.glob(f"refatoms/{z:03}_*_N{z:02}_*.h5"))
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        rec = db.get_record(z, 0)
        atoms[z] = [
            rec.rgrid.rtransform.to_string(),
            rec.get_moment(3),
            rec.rho.tolist(),
            rec.deriv.tolist(),
        ]
    versions = {"pyscf": pyscf.__version__, "horton": h.__version__, "sha256": hashes}
    print(json.dumps(dict(**versions, neutral=atoms), allow_nan=False))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "cmake",
                "-S",
                Path(__file__).parent,
                "-B",
                tmp,
                f"-DCMAKE_PREFIX_PATH={args.mbd_prefix}",
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", tmp, "--parallel", str(os.cpu_count())], check=True
        )
        client = Path(tmp) / "pin_ts"
        files = sorted(args.inputs.glob("*.xyz"))
        if not files:
            raise FileNotFoundError(args.inputs)
        with multiprocessing.get_context("fork").Pool(min(16, os.cpu_count())) as pool:
            rows = [
                json.dumps(
                    dict(**versions, **pin(path, pool, args.steps_bohr)),
                    allow_nan=False,
                )
                for path in files
            ]
        print(*rows, sep="\n")
        args.output.write_text("\n".join(rows) + "\n")
