#!/usr/bin/env python3
"""Pin the PySCF 2.15.1 level-3 energy grid and moving Becke weights.

Input geometries are illustrative, in Bohr. No orbitals or density are built.
Little-endian format: 'ATVGRID1', u32 molecule count; per molecule u32 atom
count, then (u32 Z, f64 xyz) for each atom. Then, for each parent atom, u32
shell count, followed per shell by u32 point count and f64 rows in the layout
[x, y, z, W, unpartitioned volume, dW/dR_0(x,y,z), ...].
All real points are recorded, including zeros and signed Lebedev weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pyscf
from pyscf import dft, gto
from pyscf.dft import gen_grid, radi
from pyscf.grad.rks import grids_response_becke


def pin_molecule(out, geometry, level, retention):
    # Use an empty basis; an ECP is unnecessary to
    # generate grids, but the real def2 ECP exercises elemental-Z lookup.
    ecp = {"I": "def2-svp"} if any(z == "I" for z, _ in geometry) else {}
    mol = gto.M(atom=geometry, unit="Bohr", basis={}, ecp=ecp, verbose=0)
    ks = dft.RKS(mol)
    ks.small_rho_cutoff = 0
    grid = ks.grids
    grid.level = level
    grid.radi_method = radi.treutler_ahlrichs
    grid.prune = gen_grid.nwchem_prune
    grid.radii_adjust = radi.treutler_atomic_radii_adjust
    grid.atomic_radii = radi.BRAGG_RADII
    grid.becke_scheme = gen_grid.original_becke
    grid.alignment = 1
    atomic = gen_grid.gen_atomic_grids(mol, grid.atom_grid, grid.radi_method,
                                       grid.level, grid.prune)
    direct_coords, direct_weights = gen_grid.get_partition(
        mol, atomic, grid.radii_adjust, grid.atomic_radii, grid.becke_scheme)
    grid.build(sort_grids=False)
    np.testing.assert_array_equal(grid.coords, direct_coords)
    np.testing.assert_array_equal(grid.weights, direct_weights)
    out.write(struct.pack("<I", mol.natm))
    charges = radi._atomic_radii_charges(mol)
    assert mol.nao == 0
    if ecp:
        assert np.any(mol.atom_charges() != charges)
    for charge, coord in zip(charges, mol.atom_coords()):
        out.write(struct.pack("<I3d", charge, *coord))

    parent_counts = []
    retained_counts = []
    for parent, (coords, weights, dw) in enumerate(grids_response_becke(grid)):
        # atm_idx == -1 marks padding. Match the independent energy-grid
        # traversal to the parent-grouped response by its coordinates.
        mask = grid.atm_idx == parent
        energy_xyz = grid.coords[mask]
        energy_weight = grid.weights[mask]
        volumes = grid.quadrature_weights[mask]
        energy_order = np.lexsort(energy_xyz.T)
        response_order = np.lexsort(coords.T)
        np.testing.assert_array_equal(energy_xyz[energy_order], coords[response_order])
        np.testing.assert_allclose(
            energy_weight[energy_order], weights[response_order], atol=1e-11, rtol=0
        )
        index = np.empty(len(coords), dtype=int)
        index[response_order] = energy_order
        parent_counts.append(len(coords))
        retained_counts.append(int(np.count_nonzero(np.abs(energy_weight) > retention)))
        z = charges[parent]
        nr = gen_grid._default_rad(z, level)
        rad, _ = grid.radi_method(nr, z)
        shell = np.searchsorted((rad[1:] + rad[:-1]) / 2,
                                np.linalg.norm(coords - mol.atom_coord(parent), axis=1))
        orders = grid.prune(z, rad, gen_grid._default_ang(z, level))
        np.testing.assert_array_equal(np.bincount(shell, minlength=nr), orders)
        rows = np.column_stack(
            [coords, energy_weight[index], volumes[index], dw.reshape(-1, len(coords)).T]
        )
        out.write(struct.pack("<I", nr))
        for i, order in enumerate(orders):
            out.write(struct.pack("<I", order))
            out.write(rows[shell == i].astype("<f8").tobytes())
    return {"per_parent_counts": parent_counts, "total_count": sum(parent_counts),
            "retained_per_parent_counts": retained_counts,
            "retained_total_count": sum(retained_counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).parent /
                        "inputs/spice_grid_geometries.json")
    parser.add_argument("--cases", nargs="+", choices=["H2O", "CH3Cl", "CH3I"],
                        default=["H2O", "CH3Cl", "CH3I"])
    parser.add_argument("--level", type=int, choices=[3], required=True)
    parser.add_argument("--retention-abs-weight", type=float, default=1e-30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if pyscf.__version__ != "2.15.1" or not radi.ATOM_SPECIFIC_TREUTLER_GRIDS:
        raise RuntimeError("Requires PySCF 2.15.1 with element-specific Treutler grids")
    molecules = json.loads(args.input.read_text())
    names = {"H2O": "water", "CH3Cl": "chloromethane", "CH3I": "iodomethane"}
    molecules = {names[key]: molecules[names[key]] for key in args.cases}
    counts = {}
    with args.output.open("wb") as out:
        out.write(struct.pack("<8sI", b"ATVGRID1", len(molecules)))
        for name, geometry in molecules.items():
            counts[name] = pin_molecule(out, geometry, args.level, args.retention_abs_weight)
    root = Path(pyscf.__file__).parent
    sources = ["dft/gen_grid.py", "dft/radi.py", "grad/rks.py",
               "dft/LebedevGrid.py", "data/radii.py", "lib/dft/grid_basis.c"]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        "pyscf_version": pyscf.__version__,
        "numpy_version": np.__version__,
        "radii_bohr": {str(z): float(radi.BRAGG_RADII[z]) for z in (1, 6, 8, 17, 53)},
        "treutler_xi": {str(z): radi._treutler_ahlrichs_xi[z] for z in (1, 6, 8, 17, 53)},
        "source_sha256": {name: digest(root / name) for name in sources},
        "geometry_file": args.input.name,
        "geometry_sha256": digest(args.input),
        "geometry_provenance": "Illustrative hand-specified Bohr geometries; see spice_grid_geometries.md",
        "pin_sha256": digest(args.output),
        "settings": {"level": args.level, "radial": "treutler_ahlrichs",
                     "atom_specific_treutler_grids": True, "prune": "nwchem_prune",
                     "radii_adjust": "treutler_atomic_radii_adjust",
                     "atomic_radii": "BRAGG_RADII", "becke_scheme": "original_becke",
                     "density_pruning": False, "sort_grids": False, "alignment": 1,
                     "pin_retention": "all points, including zero and negative weights",
                     "atv_retention_abs_weight": args.retention_abs_weight},
        "molecules": counts,
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
