#!/usr/bin/env python3
"""Offline real-symmetric MGGA ingredient pins; tests never import PySCF."""
import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto, lib, scf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis", default="def2-tzvppd")
    p.add_argument("--cases", nargs="+", default=["H2O", "H2O+"])
    p.add_argument("--include-indefinite", action="store_true")
    p.add_argument("--include-empty-beta", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    lib.num_threads(1)
    atoms = [("O", (0., 0., 0.)), ("H", (1.41, 1.09, -.22)),
             ("H", (-1.28, 1.13, .62))]
    coords = np.array([[.32, -.41, .73], [1.2, .8, -.4],
                       [1e-5, -2e-5, 3e-5], [1.41001, 1.08998, -.21997],
                       [8., -7., 9.], [-14., 12., 11.]])
    result = dict(pyscf_version=pyscf.__version__, python_version=sys.version,
                  numpy_version=np.__version__,
                  libxc_version=dft.libxc.__version__, basis=a.basis,
                  units="Bohr; rho Bohr^-3; gradient Bohr^-4; tau Bohr^-5",
                  source_sha256={str(Path(inspect.getfile(module)).name):
                                 hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
                                 for module in (dft.numint, dft.libxc, scf.hf, scf.uhf)},
                  density_source="RHF/UHF conv_tol=1e-13; restricted total DM / 2 per spin",
                  algorithm="eval_rho(xctype='MGGA', hermi=1, with_lapl=False)",
                  atoms=atoms, coordinates=coords.tolist(), cases=[])
    header = ["// Generated offline by pin_gaussian_xc_density.py; do not edit.",
              "#pragma once", "namespace gaussian_density_pins {"]
    def emit(name, values):
        v = np.asarray(values).ravel()
        header.append("inline constexpr double " + name + "[] = {")
        for i in range(0, len(v), 4):
            header.append("    " + ", ".join(repr(float(x)) for x in v[i:i+4]) + ",")
        header.append("};")
    emit("atoms", [xyz for _, xyz in atoms])
    emit("coords", coords)
    samples = []
    for molecule_index, name in enumerate(a.cases):
        if name not in ("H2O", "H2O+"):
            p.error("supported cases: H2O H2O+")
        mol = gto.M(atom=atoms, unit="Bohr", basis=a.basis,
                    charge=int(name.endswith("+")), spin=int(name.endswith("+")),
                    cart=False, verbose=0)
        ao = dft.numint.eval_ao(mol, coords, deriv=1)
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        mf.conv_tol = 1e-13
        mf.kernel()
        assert mf.converged
        dm = mf.make_rdm1()
        matrices = dm if mol.spin else np.array([dm * .5, dm * .5])
        # AO values depend on the molecule, not the density variant.
        emit(f"ao{molecule_index}", ao.transpose(0, 2, 1))
        variants = [("physical", matrices)]
        if a.include_indefinite:
            rng = np.random.default_rng(20261119)
            x = rng.normal(size=(mol.nao, mol.nao))
            q, _ = np.linalg.qr(x)
            signed = (q * np.linspace(-1.7, .3, mol.nao)) @ q.T
            signed = .5 * (signed + signed.T)
            variants.append(("indefinite", np.array([signed, -.37*signed])))
        if a.include_empty_beta:
            variants.append(("empty_beta", np.array([matrices[0], np.zeros_like(matrices[0])])))
        for kind, matrices in variants:
            matrices = .5 * (matrices + matrices.transpose(0, 2, 1))
            rho = np.array([dft.numint.eval_rho(mol, ao, dm, xctype="MGGA",
                                               hermi=1, with_lapl=False)
                            for dm in matrices])
            if kind == "indefinite":
                assert np.any(rho[:, 0] < 0)
            entry = dict(name=name, kind=kind, nao=mol.nao, ao_order=mol.ao_labels(),
                         basis_sha256=hashlib.sha256(json.dumps(mol._basis, sort_keys=True).encode()).hexdigest(),
                         density_matrices=matrices.tolist(), ao=ao.tolist(),
                         raw_mgga=rho.tolist())
            result["cases"].append(entry)
            idx = len(samples)
            emit(f"dm{idx}", matrices)
            emit(f"rho{idx}", rho)
            samples.append(f'    {{"{name}/{kind}", {mol.nao}, ao{molecule_index}, dm{idx}, rho{idx}}},')
    header += ["struct Case { const char* name; int nao; const double* ao; const double* dm; const double* rho; };",
               "inline constexpr Case cases[] = {", *samples, "};", "}"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    a.output.with_suffix(".h").write_text("\n".join(header) + "\n")


if __name__ == "__main__":
    main()
