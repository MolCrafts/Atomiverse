"""Drive the public C++ molecular XDM client on the archived Molden files."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.tools import molden


def check(path, client, atoms, cuda=None):
    mol, eps, c, occ, *_ = molden.load(str(path))
    z = mol.atom_charges()
    coords = mol.atom_coords()
    n = len(z)
    # Undo PySCF's normalization of the raw STO-3G contractions.
    raw = gto.M(
        atom=list(zip(z.tolist(), coords)), basis="sto-3g", unit="Bohr", verbose=0
    )
    scale = []
    for i in range(raw.nbas):
        l = raw.bas_angular(i)
        shells = gto.basis.load("sto-3g", raw.atom_symbol(raw.bas_atom(i)))
        shell = next(s for s in shells if s[0] == l and s[1][0] == raw.bas_exp(i)[0])
        ratio = raw.bas_ctr_coeff(i)[:, 0] / np.array([p[1] for p in shell[1:]])
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
        scale.extend([ratio[0]] * (2 * l + 1))
    c = c[:, occ == 2] * np.array(scale)[:, None]
    text = path.with_suffix(".txt").read_text()
    print(path.stem, text.splitlines()[0], flush=True)

    def block(title, columns):
        lines = text.split(title, 1)[1].splitlines()[2:]
        return np.array(
            [line.split()[-columns:] for line in lines[: lines.index("#")]], float
        )

    expected = float(text.split("dispersion energy ")[1].split()[0])
    moments = block("moments and volumes", 5)[:, :4]
    alpha = block("atomic polarizabilities", 1)
    population = z - block("hirshfeld charges", 1).ravel()
    pairs = block("coefficients and distances", 5)
    forces = block("dispersion forces", 3)

    def evaluate(client, x, coeff, a1=0.754):
        values = [
            n,
            *coeff.shape,
            *np.column_stack((z, x)).flatten(),
            *eps[occ == 2],
            *coeff.flatten(),
        ]
        # Atomic numbers are read as integers.
        for i in range(n):
            values[3 + 4 * i] = int(z[i])
        out = subprocess.check_output(
            [client, atoms, str(a1)], input=" ".join(map(str, values)), text=True
        )
        lines = out.splitlines()
        return (
            float(lines[0]),
            np.loadtxt(lines[1 : n + 1]),
            np.loadtxt(lines[n + 1 : -n]),
            np.loadtxt(lines[-n:]),
        )

    def compare(result, ref_forces):
        e, a, p, f = result
        np.testing.assert_allclose(a[:, :4], moments, rtol=1e-7)
        np.testing.assert_allclose(
            a[:, 4:], np.column_stack((alpha, population)), rtol=1e-7
        )
        np.testing.assert_allclose(p[:, :3], pairs[:, :3], rtol=1e-7)
        # Rvdw has six decimal places in the printed mantissa.
        np.testing.assert_allclose(p[:, 3], pairs[:, 4], atol=5.01e-7, rtol=0)
        np.testing.assert_allclose(e, expected, atol=1e-10, rtol=0)
        np.testing.assert_allclose(f, ref_forces, atol=1e-9, rtol=0)
        np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-15)

    rotated = c.copy()
    for i, label in enumerate(mol.ao_labels()):
        if label.strip().endswith("2px"):
            rotated[i : i + 3] = np.roll(c[i : i + 3], 1, axis=0)
    clients = [client, cuda] if cuda else [client]
    for transform, geometry, coeff, ref in (
        ("original", coords, c, forces),
        ("translated", coords + [1.0, -2.0, 3.0], c, forces),
        ("rotated", np.roll(coords, 1, axis=1), rotated, np.roll(forces, 1, axis=1)),
    ):
        results = [evaluate(exe, geometry, coeff) for exe in clients]
        if cuda:
            for field, cpu, gpu in zip(
                ("energy", "atoms", "pairs", "forces"), *results
            ):
                np.testing.assert_allclose(
                    gpu,
                    cpu,
                    rtol=1e-9,
                    atol=0,
                    equal_nan=False,
                    err_msg=f"{path.stem} {transform} CUDA parity {field}",
                )
                relative = np.divide(
                    np.abs(gpu - cpu),
                    np.abs(cpu),
                    out=np.zeros_like(cpu),
                    where=cpu != 0,
                )
                print(transform, field, "max relative", relative.max())
        for exe, result in zip(clients, results):
            compare(result, ref)
            print(
                transform,
                exe,
                "absolute energy and max force errors",
                abs(result[0] - expected),
                abs(result[-1] - ref).max(),
            )
        if transform == "original":
            originals = results

    for executable, base in zip(clients, originals):
        # H/O moments from gpw/basis_data/xdm_tables.h, deliberately wrong here.
        base[1][:, :3] = [
            (
                [2.8885914355298747, 18.430355994782722, 241.63646918811563]
                if zi == 1
                else [5.746314795951741, 28.947137771675433, 262.6174960595115]
            )
            for zi in z
        ]
        for bad in (base, evaluate(executable, coords, c, 0.8)):
            with np.testing.assert_raises(AssertionError):
                compare(bad, forces)


if __name__ == "__main__":
    for path in sorted(Path(__file__).parent.glob("*.molden")):
        check(path, *sys.argv[1:])
