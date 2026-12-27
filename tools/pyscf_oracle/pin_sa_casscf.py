"""Print lowest-Ms=0 state averages using PySCF's direct_spin1 solver."""

import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf


def solve(atoms, weights):
    mol = gto.M(
        atom=atoms,
        basis="sto-3g",
        cart=True,
        unit="Angstrom",
        symmetry=False,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.diis_space = 8
    mf.diis_start_cycle = 1
    mf.chkfile = None
    mf.kernel()
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-8
    mc.max_cycle_macro = 500
    mc.ah_lindep = 1e-24
    mc.ah_conv_tol = 1e-22
    ci = fci.direct_spin1.FCI(mol)
    ci.conv_tol = 1e-13
    ci.lindep = 1e-24
    ci.conv_tol_residual = 1e-11
    mc.fcisolver = ci
    mc.state_average_(weights)
    last = {}

    def record(env):
        if "max_offdiag_u" in env:
            last.update(
                macro=env["imacro"],
                density_change=env["norm_ddm"],
                energy_change=env["de"],
            )

    mc.callback = record
    mc.kernel()
    if not (mf.converged and mc.converged and np.all(mc.fcisolver.converged)):
        raise RuntimeError("Unconverged RHF, CASSCF or CI")
    return mf, mc, last


def main():
    systems = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks/systems/hf.json").read_text()
    )
    for name, count in [("h2", 2), ("water", 3), ("water_chain16", 12)]:
        system = systems[name]
        xyz = system["positions_angstrom"][:count]
        if name != "h2":
            xyz[1][1] += 0.18
        atoms = list(zip(system["atomic_numbers"][:count], xyz, strict=True))
        for weights in ([0.5, 0.5], [0.75, 0.25]):
            mf, mc, last = solve(atoms, weights)
            mol = mf.mol
            with pyscf.lib.temporary_env(gto.mole, NORMALIZE_GTO=False):
                native = mol.copy().build()
            dm = mc.make_rdm1()
            overlap = mf.get_ovlp()
            ci = mc.fcisolver
            args = (mc.ci, mc.ncas, mc.nelecas)
            gradient = mc.get_grad(casdm1_casdm2=ci.make_rdm12(*args))
            print(
                json.dumps(
                    dict(
                        pyscf=pyscf.__version__,
                        atoms=atoms,
                        unit=mol.unit,
                        basis=mol.basis,
                        cart=mol.cart,
                        symmetry=mol.symmetry,
                        spin=mol.spin,
                        charge=mol.charge,
                        weights=weights,
                        ncas=mc.ncas,
                        nelecas=mc.nelecas,
                        rhf={
                            k: getattr(mf, k)
                            for k in (
                                "init_guess",
                                "conv_tol",
                                "conv_tol_grad",
                                "max_cycle",
                                "diis_space",
                                "diis_start_cycle",
                                "cycles",
                                "converged",
                            )
                        },
                        casscf={
                            k: getattr(mc, k)
                            for k in (
                                "conv_tol",
                                "conv_tol_grad",
                                "max_cycle_macro",
                                "ah_lindep",
                                "ah_conv_tol",
                                "converged",
                            )
                        },
                        ci=dict(
                            solver="direct_spin1",
                            tol=ci.conv_tol,
                            residual=ci.conv_tol_residual,
                            lindep=ci.lindep,
                            converged=np.asarray(ci.converged).tolist(),
                        ),
                        e_hf=mf.e_tot,
                        energy=mc.e_tot,
                        roots=list(mc.e_states),
                        gaps=np.diff(mc.e_states).tolist(),
                        spin_square=list(ci.states_spin_square(*args)[0]),
                        gradient=np.linalg.norm(gradient),
                        density=dm.tolist(),
                        trace=np.trace(dm @ overlap),
                        overlap=overlap.tolist(),
                        native_overlap=native.intor_symmetric("int1e_ovlp").tolist(),
                        **last,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
