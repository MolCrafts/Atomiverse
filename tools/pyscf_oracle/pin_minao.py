"""Print PySCF's tagged MINAO projection and balanced UHF seeds before SCF."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args()
    scf.hf.remove_overlap_zero_eigenvalue = True
    scf.hf.overlap_zero_eigenvalue_threshold = 1e-6
    for name, atoms, charge, spin in json.loads(args.input.read_text()):
        mol = gto.M(
            atom=atoms,
            unit="Angstrom",
            charge=charge,
            spin=spin,
            basis=args.basis,
            cart=True,
            verbose=0,
        )
        mf = scf.UHF(mol)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
        mf.damp, mf.diis_start_cycle = 0, 1
        overlap = mf.get_ovlp()
        eigenvalues = np.linalg.eigvalsh(overlap)
        rank = int(np.count_nonzero(eigenvalues > 1e-6))
        if rank != mol.nao:
            raise ValueError(f"{name}: rank-deficient target")
        record = {
            "program": "PySCF",
            "version": pyscf.__version__,
            "name": name,
            "charge": charge,
            "spin": spin,
            "nelec": mol.nelec,
            "breaksym": 0,
            "labels": mol.ao_labels(),
            "S": overlap,
            "eigenvalues": eigenvalues,
            "minimum": eigenvalues[0],
            "rank": rank,
        }
        if name.endswith("-Hcore"):
            seed = mf.init_guess_by_1e(breaksym=0)
        else:
            dm = scf.hf.init_guess_by_minao(mol)
            record.update(
                occupations=dm.mo_occ,
                compact=dm.mo_occ[dm.mo_occ > 0],
                density=dm,
                trace=np.trace(dm @ overlap),
            )
            seed = mf.init_guess_by_minao(breaksym=0)
        record.update(seed=seed.copy(), traces=[np.trace(p @ overlap) for p in seed])
        if args.initial_only:
            hcore = mf.get_hcore()
            control = mf.init_guess_by_1e(breaksym=0)
            record.update(
                atoms=atoms,
                atomic_numbers=mol.atom_charges(),
                basis=args.basis,
                initial_ha=mf.energy_tot(seed, hcore, mf.get_veff(mol, seed)),
                hcore_ha=mf.energy_tot(control, hcore, mf.get_veff(mol, control)),
            )
            print(json.dumps(record, default=lambda a: a.tolist(), allow_nan=False))
            continue
        energy = mf.kernel(dm0=seed)
        if not mf.converged:
            raise RuntimeError(f"{name}: UHF did not converge")
        record.update(
            converged=mf.converged,
            energy_ha=energy,
            spin_square=mf.spin_square()[0],
            atomic_numbers=mol.atom_charges(),
            positions_angstrom=mol.atom_coords(unit="Angstrom"),
            gradient_ha_bohr=mf.nuc_grad_method().kernel(),
        )
        print(json.dumps(record, default=lambda a: a.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
