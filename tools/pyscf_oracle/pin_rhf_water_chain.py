"""Pin physical RHF energies and analytic forces for parallel water chains."""

import argparse
import json
import math
import sys
from pathlib import Path

import pyscf
from pyscf import gto, scf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.perf.scf.pin_pyscf import atoms


def solve(settings, waters, width=None):
    """Apply the same strict checks in the SCF loop and after canonicalization."""
    geometry = atoms("water", waters)
    if width is not None:
        geometry = [
            (number, (3.2 * (w % width), y + 3.2 * (w // width), z))
            for i, (number, (_, y, z)) in enumerate(geometry)
            for w in [i // 3]
        ]
    mol = gto.M(
        atom=geometry,
        unit="Angstrom",
        basis=settings.basis,
        cart=True,
        spin=0,
        charge=0,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf.init_guess = settings.guess
    mf.conv_tol = settings.tol
    mf.conv_tol_grad = settings.commutator_tol / math.sqrt(2)
    mf.max_cycle = settings.max_cycle
    mf.level_shift = settings.level_shift
    mf.damp = 0
    mf.conv_check = True
    history = []

    def check(state):
        delta = abs(state["e_tot"] - state["last_hf_e"])
        density = state["norm_ddm"]
        # Finish on the physical Fock once DIIS differences approach roundoff.
        if density < math.sqrt(settings.density_tol):
            mf.diis_start_cycle = mf.max_cycle
        residual = math.sqrt(2) * state["norm_gorb"]
        history.append(
            {
                "energy": state["e_tot"],
                "delta": delta,
                "density": density,
                "commutator": residual,
            }
        )
        return (
            delta < settings.tol
            and density < settings.density_tol
            and residual < settings.commutator_tol
        )

    mf.check_convergence = check
    # PySCF returns immediately if its extra diagonalization fails. Continue
    # from that determinant, counting rejected checks against the same budget.
    seed = None
    while len(history) < settings.max_cycle:
        mf.max_cycle = settings.max_cycle - len(history)
        start = len(history)
        mf.kernel(dm0=seed)
        if mf.converged and len(history) == start + mf.cycles + 1:
            break
        seed = mf.make_rdm1()
    else:
        raise RuntimeError(
            f"{waters} waters failed after {len(history)} cycles: {history[-2:]}"
        )
    return {
        "pyscf": pyscf.__version__,
        "waters": waters,
        **({"width": width} if width is not None else {}),
        "atoms_angstrom": geometry,
        "basis": mol.basis,
        "cart": mol.cart,
        "charge": mol.charge,
        "spin": mol.spin,
        "guess": mf.init_guess,
        "tol": mf.conv_tol,
        "density_tol": settings.density_tol,
        "commutator_tol": settings.commutator_tol,
        "max_cycle": settings.max_cycle,
        "level_shift": mf.level_shift,
        "damp": mf.damp,
        "cycles": len(history) - 1,
        "first": history[0],
        "last": history[-2],
        "canonical": history[-1],
        "energy_ha": mf.e_tot,
        "forces_au": (-mf.nuc_grad_method().kernel()).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--guess", default="minao")
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--density-tol", type=float, default=1e-12)
    parser.add_argument("--commutator-tol", type=float, default=1e-6)
    parser.add_argument("--max-cycle", type=int, default=200)
    parser.add_argument("--level-shift", type=float, default=0)
    args = parser.parse_args()
    with args.out.open("w") as output:
        for line in args.inputs.read_text().splitlines():
            record = json.dumps(solve(args, **json.loads(line)), allow_nan=False)
            print(record, file=output, flush=True)
            print(record, flush=True)
