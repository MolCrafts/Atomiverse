"""Generate matched PySCF Molden decks and capture printed postg values."""

import argparse
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto
from pyscf.tools import molden

SHA = "1c227da0fa5490e44e3b2a5b0c9156d5aaf22cc5"


def pin(deck, args):
    mol = gto.M(atom=deck.read_text(), unit="Bohr", basis="sto-3g", verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "pbe"
    mf.grids.level = 3
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise RuntimeError(f"SCF failed for {deck}")
    version = f"PySCF {pyscf.__version__} postg {SHA}"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "case.molden"
        molden.from_scf(mf, str(path))
        saved, _, coeff, occ, *_ = molden.load(str(path), verbose=0)
        np.testing.assert_allclose(
            saved.atom_coords(), mol.atom_coords(), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            coeff.T @ saved.intor("int1e_ovlp") @ coeff,
            np.eye(mol.nao),
            atol=1e-10,
            rtol=0,
        )
        np.testing.assert_array_equal(occ, mf.mo_occ)
        out = subprocess.check_output(
            [args.postg.resolve(), "BJ", "0.754", "1.102", path.name, "pbe"],
            cwd=temp,
            text=True,
        )
        out = "\n".join(line.rstrip() for line in out.splitlines()).rstrip() + "\n"
        n = mol.natm
        for title, rows, fields in [
            ("moments and volumes", n, 5),
            ("atomic polarizabilities", n, 1),
            ("hirshfeld charges", n, 1),
            ("coefficients and distances", n * (n + 1) // 2, 6),
            ("dispersion forces", n, 3),
            ("dispersion force constant matrix", 3 * n * (3 * n + 1) // 2, 1),
        ]:
            block = out.split(title, 1)[1].splitlines()[2:]
            if (
                block[rows].strip() != "#"
                or not np.isfinite(
                    [
                        [float(x) for x in line.split()[-fields:]]
                        for line in block[:rows]
                    ]
                ).all()
            ):
                raise ValueError((deck, title))
        energy = float(out.split("dispersion energy ")[1].split()[0])
        count = float(out.split("nelec, total")[1].split()[0])
        if (
            "closed-shell" not in out
            or not np.isfinite(energy)
            or not abs(count - mol.nelectron) < 0.001
            or "WARNING" in out
            or "fails to" in out
        ):
            raise ValueError(out[:1000])
        base = args.output / deck.stem
        base.with_suffix(".molden").write_bytes(path.read_bytes())
        base.with_suffix(".txt").write_text(
            f"{version}\nPBE energy (Ha) {mf.e_tot:.16g}\n{out}"
        )
        print(version, deck.stem, energy, "Ha")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--postg", type=Path, required=True)
    parser.add_argument("--postg-sha", choices=[SHA], required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        tasks = [
            pool.submit(pin, args.inputs / f"{name}.atom", args)
            for name in ("water", "dimer", "cluster")
        ]
        for task in tasks:
            task.result()
