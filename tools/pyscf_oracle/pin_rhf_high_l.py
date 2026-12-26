"""Offline PySCF RHF and libcint shell pins. ip1 differentiates the electron."""

import json
import sys
from pathlib import Path

import pyscf
from pin_scf import _mol
from pyscf import gto, scf


def emit(**record):
    print(
        json.dumps(dict(pyscf=pyscf.__version__, **record), allow_nan=False), flush=True
    )


deck = json.loads(Path(sys.argv[1]).read_text())


def pin(mol, **metadata):
    mf = scf.RHF(mol)
    mf.max_cycle = 200
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("unconverged RHF")
    emit(
        **metadata,
        charge=mol.charge,
        basis=mol.basis,
        cart=mol.cart,
        nao=mol.nao,
        energy=mf.e_tot,
        gradient=mf.nuc_grad_method().kernel().tolist(),
    )


for charge in (1, 0):
    mol = gto.M(
        atom=deck["atoms"][: 3 - charge],
        basis=deck["basis"],
        unit=deck["unit"],
        charge=charge,
        verbose=0,
    )
    if max(mol.bas_angular(i) for i in range(mol.nbas)) != 4:
        raise ValueError("expected orbital g shells")
    pin(mol)

for basis, cart in deck["water"]:
    pin(_mol("water", basis, 0, 0, cart))
pin(_mol("h2", "cc-pvdz", 0, 0, False))

for case, positions in deck["water_angstrom"].items():
    pin(
        gto.M(
            atom=list(zip("OHH", positions)),
            basis="6-31g*",
            unit="Angstrom",
            cart=True,
            verbose=0,
        ),
        case=case,
    )
pin(
    gto.M(
        atom=deck["atoms"], basis=deck["basis"], unit=deck["unit"], cart=True, verbose=0
    ),
    case="cartesian_znh2",
)

for ell in range(5):
    emit(l=ell, transform=gto.cart2sph(ell, normalized="sp").tolist())

basis = [[ell, *deck["primitives"]] for ell in range(5)] + [[4, [0.9, 1.0]]]
mol = gto.M(atom=deck["blocks"], basis={"H": basis}, unit=deck["unit"], verbose=0)
emit(
    shells=mol._bas.tolist(),
    coefficients=[mol._libcint_ctr_coeff(i).ravel().tolist() for i in range(6)],
)
for suffix in ("cart", "sph"):
    for ell in range(5):
        pair = (4, 6 + ell)
        for op in ("ovlp", "kin", "nuc", "ipovlp", "ipkin", "ipnuc", "iprinv"):
            name = "int1e_" + op + "_" + suffix
            for atom in range(mol.natm) if op == "iprinv" else [0]:
                with mol.with_rinv_at_nucleus(atom):
                    v = mol.intor_by_shell(name, pair)
                emit(
                    operator=name,
                    shells=pair,
                    nucleus=atom,
                    middle=v[..., v.shape[-2] // 2, v.shape[-1] // 2].tolist(),
                    first=v[..., 0, 0].tolist(),
                    last=v[..., -1, -1].tolist(),
                )
    seen = set()
    for quartet in [(5,) * 4, (4, 4, 10, 10)] + [
        (4, 10, 16, 18 + ell) for ell in range(5)
    ]:
        for i, j, k, m in (quartet, quartet[2:] + quartet[:2]):
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, m), (m, k)):
                    if (a, b, c, d) in seen:
                        continue
                    seen.add((a, b, c, d))
                    for op in ("int2e_", "int2e_ip1_"):
                        name = op + suffix
                        v = mol.intor_by_shell(name, (a, b, c, d))
                        emit(
                            operator=name,
                            shells=[a, b, c, d],
                            middle=v[(..., *(n // 2 for n in v.shape[-4:]))].tolist(),
                            first=v[..., 0, 0, 0, 0].tolist(),
                            last=v[..., -1, -1, -1, -1].tolist(),
                        )
