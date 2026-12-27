"""Print PySCF ground-state Mulliken charges and spin populations as JSON Lines."""

import argparse
import json

import numpy as np
import pyscf
from pin_scf import _mol
from pyscf import scf


def pin(geometry, basis, cart, spin, *, diis_space=None, max_cycle=200):
    mol = _mol(geometry, basis, 0, spin, cart)
    mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.init_guess = "minao"
    if spin:
        mf.init_guess_breaksym = 0  # Match the equal initial spin densities.
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = max_cycle
    extra = {}
    if diis_space is not None:
        mf.diis_space = diis_space
        mf.diis_start_cycle = 1
        mf.damp = 0.0
        mf.max_memory = 4000
        mf.direct_scf_tol = 1e-16

        def capture(env):
            extra.update(
                delta_e=abs(env["e_tot"] - env["last_hf_e"]), gradient=env["norm_gorb"]
            )

        mf.callback = capture
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{geometry} {basis} did not converge")
    dm = mf.make_rdm1()
    overlap = mf.get_ovlp()
    _, charges = mf.mulliken_pop(mol, dm, s=overlap, verbose=0)
    channels = dm if spin else (dm / 2, dm / 2)
    _, spins = scf.uhf.mulliken_spin_pop(mol, channels, s=overlap, verbose=0)
    if diis_space is not None:
        gradient = np.linalg.norm(
            mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock(dm=dm))
        )
        if not (
            extra["delta_e"] < mf.conv_tol
            and max(extra["gradient"], gradient) < mf.conv_tol_grad
        ):
            raise RuntimeError(f"{geometry}: {extra}, published gradient {gradient}")
        extra.update(
            published_gradient=gradient,
            direct_scf_tol=mf.direct_scf_tol,
            spin_square=mf.spin_square()[0],
            damping=mf.damp,
            diis_space=mf.diis_space,
            diis_start_cycle=mf.diis_start_cycle,
            overlap=overlap.round(14).tolist(),
            seed=mf.get_init_guess().round(14).tolist(),
            occupations=mf.mo_occ.tolist(),
            occupied=[
                c[:, f > 0].round(14).tolist()
                for c, f in zip(mf.mo_coeff, mf.mo_occ, strict=True)
            ],
            frontier=[
                [e[n - 1], e[n]] for e, n in zip(mf.mo_energy, mol.nelec, strict=True)
            ],
        )
    return dict(
        **extra,
        pyscf=pyscf.__version__,
        geometry=geometry,
        z=mol.atom_charges().tolist(),
        angstrom=mol.atom_coords(unit="Angstrom").tolist(),
        basis=basis,
        cart=cart,
        nao=mol.nao,
        nelec=mol.nelec,
        charge=mol.charge,
        guess=mf.init_guess,
        tol=mf.conv_tol,
        grad=mf.conv_tol_grad,
        max_iter=mf.max_cycle,
        cycles=mf.cycles,
        energy_ha=mf.e_tot,
        charges=charges.tolist(),
        spins=spins.tolist(),
        charge_sum=sum(charges),
        spin_sum=sum(spins),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oh-chain", action="store_true")
    if parser.parse_args().oh_chain:
        for n, space, cycles in ((5, 6, 200), (16, 8, 400)):
            record = pin(
                f"oh{n}", "def2-SVP", False, n, diis_space=space, max_cycle=cycles
            )
            print(json.dumps(record, allow_nan=False), flush=True)
        raise SystemExit
    for name, spin_excess in (("water", 0), ("o2", 2), ("oh", 1)):
        for orbital_basis, cartesian in (("6-31G*", True), ("cc-pVDZ", False)):
            print(
                json.dumps(
                    pin(name, orbital_basis, cartesian, spin_excess), allow_nan=False
                )
            )
