"""Print PySCF ground-state Mulliken charges and spin populations as JSON Lines."""

import json

import pyscf
from pin_scf import _mol
from pyscf import scf


def pin(geometry, basis, cart, spin):
    mol = _mol(geometry, basis, 0, spin, cart)
    mf = scf.UHF(mol) if spin else scf.RHF(mol)
    mf.init_guess = "minao"
    if spin:
        mf.init_guess_breaksym = 0  # Match the equal initial spin densities.
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{geometry} {basis} did not converge")
    dm = mf.make_rdm1()
    overlap = mf.get_ovlp()
    _, charges = mf.mulliken_pop(mol, dm, s=overlap, verbose=0)
    channels = dm if spin else (dm / 2, dm / 2)
    _, spins = scf.uhf.mulliken_spin_pop(mol, channels, s=overlap, verbose=0)
    return dict(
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
    for name, spin_excess in (("water", 0), ("o2", 2), ("oh", 1)):
        for orbital_basis, cartesian in (("6-31G*", True), ("cc-pVDZ", False)):
            print(
                json.dumps(
                    pin(name, orbital_basis, cartesian, spin_excess), allow_nan=False
                )
            )
