"""Pin RHF CDIIS histories and occupied spaces from PySCF scf.hf.kernel."""

import argparse
import json
from itertools import product
from pathlib import Path

import pyscf
from pyscf import gto, scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", default="water")
    parser.add_argument("--basis", default="def2-SVP")
    parser.add_argument("--guess", choices=["hcore"], default="hcore")
    parser.add_argument("--spaces", type=int, nargs="+", default=[2, 8])
    parser.add_argument("--starts", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--conv-tol", type=float, default=1e-12)
    parser.add_argument("--conv-tol-grad", type=float, default=1e-8)
    parser.add_argument("--max-cycle", type=int, default=200)
    parser.add_argument("--trajectory", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "benchmarks/systems/hf.json"
    system = json.loads(source.read_text())[args.system]
    atoms = list(
        zip(system["atomic_numbers"], system["positions_angstrom"], strict=True)
    )
    mol = gto.M(atom=atoms, unit="Angstrom", basis=args.basis, cart=False, verbose=0)
    for space, start in product(args.spaces, args.starts):
        mf = scf.RHF(mol)
        mf.chkfile = None
        mf.init_guess = "1e"
        mf.diis_space = space
        mf.diis_start_cycle = start
        mf.conv_tol = args.conv_tol
        mf.conv_tol_grad = args.conv_tol_grad
        mf.max_cycle = args.max_cycle
        mf.damp = mf.level_shift = 0.0
        trajectory = []
        if args.trajectory:
            mf.callback = lambda env: trajectory.append(
                {
                    key: float(env[key])
                    for key in ("cycle", "e_tot", "norm_gorb", "norm_ddm")
                }
            )
        initial = mf.energy_tot(dm=mf.get_init_guess(key=mf.init_guess))
        mf.kernel()
        record = dict(
            pyscf=pyscf.__version__,
            requested=vars(args),
            atoms_angstrom=atoms,
            basis=mol.basis,
            cart=mol.cart,
            spin=mol.spin,
            charge=mol.charge,
            init_guess=mf.init_guess,
            space=mf.diis_space,
            start=mf.diis_start_cycle,
            conv_tol=mf.conv_tol,
            conv_tol_grad=mf.conv_tol_grad,
            max_cycle=mf.max_cycle,
            damp=mf.damp,
            level_shift=mf.level_shift,
            conv_check=mf.conv_check,
            initial=initial,
            trajectory=trajectory,
            converged=bool(mf.converged),
            cycles=mf.cycles,
            energy=mf.e_tot,
            occupations=mf.mo_occ.tolist(),
            orbital_energies=mf.mo_energy.tolist(),
            labels=mol.ao_labels(),
            overlap=mf.get_ovlp().tolist(),
            occupied=mf.mo_coeff[:, mf.mo_occ > 0].tolist(),
        )
        print(json.dumps(record, allow_nan=False), flush=True)
        if not mf.converged:
            raise RuntimeError(f"RHF failed for space={space}, start={start}")


if __name__ == "__main__":
    main()
