"""Print independent observations for three-layer ONIOM, before composition."""

import argparse
import json
from pathlib import Path

import openmm as mm
import pyscf
from pin_oniom_two import KE, low
from pyscf import gto, scf


def observe(deck, region, basis):
    atoms = [(deck["atomic_number"][i], deck["xyz_A"][i]) for i in region["rows"]]
    atoms.extend((1, xyz) for _, _, xyz in region["caps"])
    charge = region.get("charge", 0)
    electrons = sum(z for z, _ in atoms) - charge
    if electrons % 2:
        raise ValueError("Capped region must be closed shell")
    mol = gto.M(
        atom=atoms, basis=basis, charge=charge, spin=0, unit="Angstrom", verbose=0
    )
    method = scf.RHF(mol)
    method.conv_tol = deck["tol_Ha"]
    method.conv_tol_grad = deck["grad_tol"]
    method.max_cycle = 100
    energy = method.kernel()
    if not method.converged:
        raise RuntimeError("RHF failed to converge")
    return dict(
        basis=basis,
        charge=charge,
        electrons=electrons,
        nao=mol.nao,
        cycles=method.cycles,
        energy_Ha=energy,
        gradient_Ha_Bohr=method.nuc_grad_method().kernel().tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--platform", default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.deck.read_text())
    platform = mm.Platform.getPlatformByName(args.platform)
    real = low(deck, list(range(len(deck["xyz_A"]))), platform)
    for name, (s, i, basis, bonds) in deck.pop("cases").items():
        model, region = deck["regions"][s], deck["regions"][i]
        electronic = [
            observe(deck, model, basis),
            observe(deck, model, "STO-3G"),
            observe(deck, region, "STO-3G"),
        ]
        intermediate = low(deck, region["rows"], platform)
        for k in (0, 1):
            print(
                json.dumps(
                    dict(
                        case=name,
                        deck=deck,
                        s=s,
                        i=i,
                        bonds=bonds,
                        electronic=electronic,
                        low_intermediate=intermediate[k],
                        low_real=real[k],
                        with_coulomb=bool(k),
                        ke_eV_A=KE,
                        platform=args.platform,
                        openmm=mm.version.full_version,
                        pyscf=pyscf.__version__,
                    ),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    main()
