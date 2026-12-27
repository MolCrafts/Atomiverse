"""Print one Cartesian STO-3G water dimer CASSCF(4,4) reference."""

import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, mcscf, scf


def main():
    source = Path(__file__).resolve().parents[2] / "benchmarks/systems/hf.json"
    chain = json.loads(source.read_text())["water_chain16"]
    atoms = list(
        zip(chain["atomic_numbers"][:6], chain["positions_angstrom"][:6], strict=True)
    )
    mol = gto.M(
        atom=atoms,
        basis="sto-3g",
        cart=True,
        charge=0,
        spin=0,
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.diis_space = 8
    mf.diis_start_cycle = 1
    mf.damp = 0
    mf.chkfile = None
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")

    mc = mcscf.CASSCF(mf, 4, 4)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-8
    mc.max_cycle_macro = 500
    macros = {}

    def record(env):
        # mc1step.kernel calls back after microsteps too. The last call
        # for each macroiteration follows the refreshed CASCI solve.
        if "max_offdiag_u" in env:
            macros[env["imacro"]] = {
                key: env[key]
                for key in (
                    "imacro",
                    "e_tot",
                    "de",
                    "norm_gorb0",
                    "norm_ddm",
                    "max_offdiag_u",
                )
            }

    mc.callback = record
    mc.kernel()
    if not mc.converged:
        raise RuntimeError("CASSCF did not converge")
    dm, _ = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    spin2, multiplicity = mc.fcisolver.spin_square(mc.ci, mc.ncas, mc.nelecas)
    print(
        json.dumps(
            {
                "pyscf": pyscf.__version__,
                "atoms": atoms,
                "unit": mol.unit,
                "basis": mol.basis,
                "cart": mol.cart,
                "charge": mol.charge,
                "spin": mol.spin,
                "rhf": {
                    key: getattr(mf, key)
                    for key in (
                        "init_guess",
                        "conv_tol",
                        "conv_tol_grad",
                        "max_cycle",
                        "diis_space",
                        "diis_start_cycle",
                        "damp",
                        "chkfile",
                        "cycles",
                        "converged",
                    )
                },
                "casscf": {
                    key: getattr(mc, key)
                    for key in (
                        "ncore",
                        "ncas",
                        "nelecas",
                        "conv_tol",
                        "conv_tol_grad",
                        "max_cycle_macro",
                        "max_stepsize",
                        "small_rot_tol",
                        "converged",
                    )
                },
                "macroiterations": len(macros),
                "macros": list(macros.values()),
                "e_hf_ha": mf.e_tot,
                "e_tot_ha": mc.e_tot,
                "e_corr_ha": mc.e_tot - mf.e_tot,
                "spin_square": spin2,
                "multiplicity": multiplicity,
                "ao_labels": mol.ao_labels(),
                "overlap": mf.get_ovlp().tolist(),
                "density": mc.make_rdm1().tolist(),
                "active_occupations": np.linalg.eigvalsh(dm)[::-1].tolist(),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
