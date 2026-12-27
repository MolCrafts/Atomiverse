"""Print PySCF UCCSD controls, including an unmixed update at the result."""

import argparse
import json

import numpy as np
import pyscf
from pin_scf import _mol
from pyscf import cc, scf


def pin(args, case, cap, expected):
    geom, spin = case.split(":")
    mol = _mol(geom, args.basis, args.charge, int(spin), args.cart)
    mf = scf.UHF(mol)
    mf.conv_tol = args.scf_tol
    mf.max_cycle = args.max_cycle
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{case} failed UHF")
    mycc = cc.UCCSD(mf)
    mycc.conv_tol = args.cc_tol
    mycc.conv_tol_normt = args.norm_tol
    mycc.max_cycle = cap
    eris = mycc.ao2mo()
    incoming = []

    def record(env):
        delta = mycc.amplitudes_to_vector(
            env["t1new"], env["t2new"]
        ) - mycc.amplitudes_to_vector(env["t1"], env["t2"])
        incoming.append(float(np.linalg.norm(delta)))

    mycc.callback = record
    corr, t1, t2 = mycc.kernel(eris=eris)
    delta = mycc.amplitudes_to_vector(
        *mycc.update_amps(t1, t2, eris)
    ) - mycc.amplitudes_to_vector(t1, t2)
    row = {
        "pyscf": pyscf.__version__,
        "case": case,
        "basis": args.basis,
        "cart": args.cart,
        "charge": args.charge,
        "electrons": mol.nelec,
        "s2": mf.spin_square()[0],
        "uhf": mf.e_tot,
        "corr": corr,
        "total": mycc.e_tot,
        "scf_ok": mf.converged,
        "cc_ok": mycc.converged,
        "scf_cycles": mf.cycles,
        "cc_cycles": mycc.cycles,
        "pre_diis_l2": incoming[-1],
        "l2": np.linalg.norm(delta),
        "maximum": np.max(np.abs(delta)),
    }
    print(json.dumps(row, allow_nan=False))
    if mycc.converged != expected or (expected and row["l2"] >= args.norm_tol):
        raise RuntimeError(f"{case} unexpected convergence or residual")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--cart", action="store_true")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--scf-tol", type=float, default=1e-12)
    parser.add_argument("--cc-tol", type=float, default=1e-12)
    parser.add_argument("--norm-tol", type=float, default=1e-10)
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--nonconvergence-cycle", type=int, default=1)
    options = parser.parse_args()
    for name in options.cases:
        pin(options, name, options.max_cycle, True)
    pin(options, options.cases[0], options.nonconvergence_cycle, False)
