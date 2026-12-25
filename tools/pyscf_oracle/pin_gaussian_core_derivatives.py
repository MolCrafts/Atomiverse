#!/usr/bin/env python3
"""Offline core pins; tests never invoke Python or PySCF.

Source transplant: PySCF 2.15.1 grad/rhf.py get_hcore, hcore_generator,
grad_nuc (Apache-2.0, Copyright PySCF Developers); libcint v6.2.0
src/g1e.c, cint1e.c, autocode/grad1.c and intor1.c (Apache-2.0,
Copyright (C) 2013- Qiming Sun). ECP U/dU is deliberately separate.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.grad import rhf


def density(mol, phase=0.2):
    i = np.arange(mol.nao)[:, None] + 1
    c = np.sin(i * np.arange(1, 4)[None, :] * 0.173 + phase) / np.sqrt(mol.nao)
    return c @ c.T


def controls():
    rows = []
    atoms = [
        ("H0", (0.1, -0.2, 0.3)),
        ("H1", (0.8, 0.1, -0.4)),
        ("H2", (-0.2, 0.6, 0.5)),
        ("H3", (0.3, -0.5, 0.9)),
    ]
    basis = {
        a[0]: [[l, [0.04, 0.3], [0.7, 0.5], [12.0, 0.2]]] for l, a in enumerate(atoms)
    }

    def make(at=atoms, bas=basis, **kw):
        return gto.M(atom=at, basis=bas, unit="Bohr", verbose=0, **kw)

    base = make()
    for cart in [True, False]:
        mol = base.copy()
        mol.cart = cart
        rows.append(("through_f_" + ("cart" if cart else "sph"), mol, density(mol)))
    mol = base.copy()
    rows += [
        ("signed", mol, density(mol) - 2 * density(mol, 0.9)),
        ("zero", mol, np.zeros((mol.nao, mol.nao))),
        ("shared", mol, 2 * density(mol)),
    ]
    at = [
        ("B0", atoms[0][1]),
        ("Br1", atoms[1][1]),
        ("I2", atoms[2][1]),
        ("B3", atoms[3][1]),
    ]
    bas = {
        name: [
            next(
                s
                for s in reversed(gto.basis.load("def2-tzvppd", name.rstrip("0123")))
                if s[0] == l
            )
        ]
        for l, (name, _) in enumerate(at)
    }
    mol = make(at, bas, ecp={"I": gto.basis.load_ecp("def2-tzvppd", "I")}, spin=0)
    rows.append(("B_Br_I_effective25", mol, density(mol)))
    # Empty-basis real nuclei and independently movable ghost shell rows.
    at = [
        ("ghost-H0", atoms[0][1]),
        ("ghost-H1", atoms[0][1]),
        ("ghost-H2", atoms[2][1]),
        ("ghost-H3", atoms[3][1]),
        ("H4", (1.4, -0.8, 0.2)),
        ("H5", (-0.7, 0.9, -1.0)),
    ]
    bas = {at[l][0]: basis[atoms[l][0]] for l in range(4)}
    mol = make(at, bas)
    rows.append(("coincident_distinct_shells", mol, density(mol)))
    moved = mol.copy()
    xyz = mol.atom_coords()
    xyz[0, 1] += 0.12
    moved.set_geom_(xyz, unit="Bohr")
    rows.append(("basis_motion", moved, density(mol)))
    moved = mol.copy()
    xyz = mol.atom_coords()
    xyz[4, 2] -= 0.19
    moved.set_geom_(xyz, unit="Bohr")
    rows.append(("operator_motion", moved, density(mol)))
    perm = base.copy()
    perm._bas = perm._bas[[3, 1, 0, 2]].copy()
    loc = base.ao_loc_nr()
    order = np.concatenate([np.arange(loc[i], loc[i + 1]) for i in [3, 1, 0, 2]])
    rows.append(("permuted", perm, density(base)[np.ix_(order, order)]))
    for charge in [0, 1]:
        water = gto.M(
            atom=[
                ("O", (0, 0, 0)),
                ("H", (1.41, 1.09, -0.22)),
                ("H", (-1.28, 1.13, 0.62)),
            ],
            basis="def2-tzvppd",
            unit="Bohr",
            charge=charge,
            spin=charge,
            verbose=0,
        )
        rows.append(("water" if not charge else "water_cation", water, density(water)))
        if not charge:
            moved = water.copy()
            moved.set_geom_(water.atom_coords() + 1.7, unit="Bohr")
            rows.append(("translated_water", moved, density(water)))
    return rows


def reference(mol, dm):
    """Independent complete intors, both AO legs, every operator, and fixed P."""
    loc = mol.ao_loc_nr()
    t = mol.intor("int1e_kin")
    v = mol.intor("int1e_nuc")
    dt = -mol.intor("int1e_ipkin", comp=3)
    dv = -mol.intor("int1e_ipnuc", comp=3)
    op = []
    for c, z in enumerate(mol.atom_charges()):
        with mol.with_rinv_at_nucleus(c):
            ip = mol.intor("int1e_iprinv", comp=3)
        op.append(-z * (ip + ip.transpose(0, 2, 1)))
    op = np.asarray(op)
    kb = np.array(
        [
            2 * np.einsum("xij,ij->x", dt[:, i:j], dm[i:j])
            for i, j in zip(loc[:-1], loc[1:])
        ]
    )
    vb = np.array(
        [
            2 * np.einsum("xij,ij->x", dv[:, i:j], dm[i:j])
            for i, j in zip(loc[:-1], loc[1:])
        ]
    )
    oc = np.einsum("cxij,ij->cx", op, dm)
    # Use grad_nuc itself on just charged nuclei: zero-charge coincident ghost
    # rows are excluded from its pair-distance denominator, then embedded.
    charged = np.flatnonzero(mol.atom_charges())
    nn = np.zeros((mol.natm, 3))
    en = 0.0
    if len(charged):
        real = mol
        if len(charged) != mol.natm:
            real = mol.copy()
            real._atm = np.asarray(mol._atm[charged], dtype=np.int32, order="C")
        nn[charged] = rhf.grad_nuc(real)
        en = real.energy_nuc()
    combined = np.concatenate([kb + vb, oc + nn])
    response = np.concatenate(
        [
            [np.einsum("ij,ij", t, dm), np.einsum("ij,ij", v, dm), en],
            kb.ravel(),
            vb.ravel(),
            oc.ravel(),
            nn.ravel(),
            combined.ravel(),
        ]
    )
    total = sum(
        (loc[a + 1] - loc[a]) * (loc[b + 1] - loc[b])
        for a in range(mol.nbas)
        for b in range(a + 1)
    ) * (14 + 3 * mol.natm)
    packed = np.empty(total)
    off = 0
    for a in range(mol.nbas):
        for b in range(a + 1):
            sa = slice(loc[a], loc[a + 1])
            sb = slice(loc[b], loc[b + 1])
            block = np.concatenate(
                [
                    t[None, sa, sb],
                    v[None, sa, sb],
                    dt[:, sa, sb],
                    dt.transpose(0, 2, 1)[:, sa, sb],
                    dv[:, sa, sb],
                    dv.transpose(0, 2, 1)[:, sa, sb],
                    op[:, :, sa, sb].reshape(
                        -1, loc[a + 1] - loc[a], loc[b + 1] - loc[b]
                    ),
                ]
            )
            packed[off : off + block.size] = block.ravel()
            off += block.size
    return packed, response


def write(path, rows):
    metadata = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(b"ATVCOR01")
        out.write(struct.pack("<I", len(rows)))

        def uint(x):
            out.write(struct.pack("<I", int(x)))

        def doubles(x):
            out.write(np.asarray(x, dtype="<f8").tobytes())

        for name, mol, dm in rows:
            assert all(mol.bas_nctr(i) == 1 for i in range(mol.nbas))
            data = name.encode()
            uint(len(data))
            out.write(data)
            uint(mol.nbas)
            uint(mol.natm)
            uint(mol.nao)
            uint(not mol.cart)
            for sh in range(mol.nbas):
                l, n = mol.bas_angular(sh), mol.bas_nprim(sh)
                coeff = mol._env[mol._bas[sh, gto.PTR_COEFF] :][:n].copy()
                if l < 2:
                    coeff *= math.sqrt((1 if l == 0 else 3) / (4 * math.pi))
                uint(l)
                uint(n)
                uint(mol.bas_atom(sh))
                doubles(mol.atom_coord(mol.bas_atom(sh)))
                doubles(mol.bas_exp(sh))
                doubles(coeff)
            for z, xyz in zip(mol.atom_charges(), mol.atom_coords()):
                uint(z)
                doubles(xyz)
            doubles(dm)
            packed, response = reference(mol, dm)
            out.write(struct.pack("<Q", packed.size))
            doubles(packed)
            uint(response.size)
            doubles(response)
            metadata.append(
                dict(
                    name=name,
                    nbas=mol.nbas,
                    natm=mol.natm,
                    nao=mol.nao,
                    cart=mol.cart,
                    atom_charges=mol.atom_charges().tolist(),
                    atoms_bohr=mol.atom_coords().tolist(),
                    shell_atom=mol._bas[:, gto.ATOM_OF].tolist(),
                    ao_order=mol.ao_labels(),
                    # PySCF builds element maps from sets; stabilize sidecar
                    # order across Python hash seeds without changing intors.
                    basis=dict(sorted(mol._basis.items())),
                    atoms=mol._atom,
                    charge=mol.charge,
                    spin=mol.spin,
                    ecp=mol._ecp,
                    output_doubles=packed.size,
                    response_doubles=response.size,
                )
            )
    return metadata


def fingerprint():
    root = Path(pyscf.__file__).parent
    paths = [
        Path(__file__),
        Path(rhf.__file__),
        root / "gto/mole.py",
        root / "lib/libcgto.so",
    ]
    paths += list((root / "lib").glob("**/libcint.so*"))
    src = Path("/root/data/dft-loop/oracle-src/libcint-v6.2.0")
    paths += [
        src / p
        for p in [
            "src/g1e.c",
            "src/cint1e.c",
            "src/g2e.c",
            "src/autocode/grad1.c",
            "src/autocode/intor1.c",
            "LICENSE",
        ]
    ]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--spice-hdf5", type=Path, required=True)
    p.add_argument("--spice-group", default="103147721")
    p.add_argument("--spice-conformer", type=int, default=0)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("tools/pyscf_oracle/pins/core_derivatives.bin"),
    )
    p.add_argument(
        "--spice-output",
        type=Path,
        default=Path("tools/pyscf_oracle/pins/core_derivatives_spice.bin"),
    )
    a = p.parse_args()
    assert pyscf.__version__ == "2.15.1"
    lib.num_threads(a.threads)
    import h5py

    with h5py.File(a.spice_hdf5, "r") as f:
        group = f[a.spice_group]
        z = group["atomic_numbers"][:]
        xyz = group["conformations"][a.spice_conformer]
        assert group["conformations"].attrs["units"] in ["bohr", b"bohr"]
    mol = gto.M(
        atom=list(zip(z.astype(int).tolist(), xyz.tolist())),
        unit="Bohr",
        basis="def2-tzvppd",
        ecp={
            gto.mole._symbol(int(q)): gto.basis.load_ecp(
                "def2-tzvppd", gto.mole._symbol(int(q))
            )
            for q in set(z)
            if q > 36
        },
        spin=int(sum(z) % 2),
        verbose=0,
    )
    assert mol.natm == 27 and mol.nbas == 243 and mol.nao == 639
    meta = write(a.output, controls())
    spice = write(
        a.spice_output,
        [(f"SPICE_{a.spice_group}_conf{a.spice_conformer}", mol, density(mol))],
    )
    common = dict(
        pyscf=pyscf.__version__,
        libcint="6.2.0",
        threads=a.threads,
        units="Hartree, Bohr, Hartree/Bohr",
        source_sha256=fingerprint(),
        basis_normalization="libcint normalized radial contractions; common s/p angular factor absorbed in native coefficients; Cartesian order libcint, spherical order PySCF",
        density="real symmetric spin-summed fixed P, deterministic; no SCF or ECP U/dU",
        layout="canonical shell pairs a>=b; component,bra AO,ket AO; T,V,dTa_xyz,dTb_xyz,dVa_xyz,dVb_xyz,dVc(nucleus,xyz)",
        response="Ekin,Enuc_attraction,Enn; kinetic_basis,attraction_basis,attraction_operator,nuclear_repulsion,combined(shell then nucleus)",
    )
    for path, records in [(a.output, meta), (a.spice_output, spice)]:
        data = dict(
            common,
            records=records,
            output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        if path == a.spice_output:
            data["spice"] = dict(
                path=str(a.spice_hdf5),
                group=a.spice_group,
                conformer=a.spice_conformer,
                checksum_sidecar=a.spice_hdf5.with_suffix(".hdf5.md5").read_text(),
                scope="complete frozen core term only; not SCF observable acceptance",
            )
        path.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
        print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
