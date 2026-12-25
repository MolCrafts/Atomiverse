#!/usr/bin/env python3
"""Offline checksum-locked SPICE extraction and PySCF pins; never run by CTest.

Moment contractions follow PySCF scf/hf.py dip_moment/quad_moment, retaining
nuc_q-elec_q BEFORE the latter's traceless conversion. Gradient/grid response
and dispersion use PySCF grad/rks.py and dispersion/dftd3.py, not reimplementations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np

MD5 = 'bfba2224b6540e1390a579569b475510'
FIELDS = {
    'conformations': ('bohr', (None, 3), 'float32'),
    'dft_total_energy': ('hartree', (), 'float64'),
    'dft_total_gradient': ('hartree/bohr', (None, 3), 'float32'),
    'scf_dipole': ('elementary_charge*bohr', (3,), 'float32'),
    'scf_quadrupole': ('elementary_charge*bohr^2', (3, 3), 'float32'),
}


def mapped_charge(smiles):
    """Read explicit bracket formal charges; atom-map numbers are not charges."""
    charge = 0
    for atom in re.findall(r'\[([^]]+)\]', smiles):
        atom = re.sub(r':\d+$', '', atom)
        for sign, number in re.findall(r'([+-])(\d*)', atom):
            charge += (1 if sign == '+' else -1) * int(number or '1')
    return charge


def extract(group, index):
    """Preserve source values/dtypes without centering, rotating or atom sorting."""
    z = group['atomic_numbers'][:]
    smiles = group['smiles'][0].decode()
    if mapped_charge(smiles) != 0:
        raise ValueError('Subset requires neutral mapped SMILES')
    if index < 0 or index >= len(group['conformations']):
        raise ValueError('Conformer index out of range')
    fields = {}
    for name, (unit, shape, dtype) in FIELDS.items():
        ds = group[name]
        expected = tuple(len(z) if dim is None else dim for dim in shape)
        if ds.attrs.get('units') != unit or ds.shape[1:] != expected or str(ds.dtype) != dtype:
            raise ValueError(f'{group.name}/{name}: unexpected units, shape or dtype')
        fields[name] = {'units': unit, 'dtype': str(ds.dtype), 'value': ds[index].tolist()}
    return {'source_group': group.name, 'subset': group['subset'][0].decode(),
            'mapped_smiles': smiles, 'charge': 0, 'spin': 0, 'conformer_index': index,
            'atomic_numbers': z.tolist(), 'atomic_numbers_dtype': str(z.dtype),
            'spice': fields}


def raw_quadrupole(charges, coordinates, rr, density):
    """PySCF 2.15.1 hf.quad_moment contraction before its traceless transform.

    charges must be mol.atom_charges() (effective ionic charges for ECP),
    coordinates and rr must share the same origin. Sum UKS spin channels as
    hf.quad_moment does; this helper deliberately imports no PySCF.
    """
    density = np.asarray(density)
    if density.ndim != 2:
        density = density[0] + density[1]
    electronic = (np.asarray(rr).reshape(3, 3, -1) @ density.ravel()).real
    nuclear = np.einsum('g,gx,gy->xy', charges, coordinates, coordinates)
    return nuclear - electronic


def pin(record):
    import pyscf
    from pyscf import dft, gto
    from pyscf.dft import gen_grid, radi
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    z = record['atomic_numbers']
    xyz = np.asarray(record['spice']['conformations']['value'])
    symbols = [gto.mole._symbol(x) for x in z]
    basis = dict.fromkeys(sorted(set(symbols)), 'def2-tzvppd')
    ecp = {s: name for s, name in basis.items() if gto.charge(s) > 36}
    mol = gto.M(atom=list(zip(symbols, xyz)), unit='Bohr', basis=basis,
                ecp=ecp, cart=False, charge=0, spin=0, verbose=0)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlc = False
    mf.disp = None  # Explicit two-body correction below, exactly once.
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 200
    mf.small_rho_cutoff = 0
    mf.grids.level = 3
    mf.grids.radi_method = radi.treutler_ahlrichs
    mf.grids.prune = gen_grid.nwchem_prune
    mf.grids.radii_adjust = radi.treutler_atomic_radii_adjust
    mf.grids.atomic_radii = radi.BRAGG_RADII
    mf.grids.becke_scheme = gen_grid.original_becke
    mf.grids.alignment = 1
    energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF not converged: {record["source_group"]}/{record["conformer_index"]}')
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    grad = gradient.kernel()
    dispersion = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
    dm = mf.make_rdm1()
    with mol.with_common_orig((0., 0., 0.)):
        rr = mol.intor_symmetric('int1e_rr', comp=9).reshape(3, 3, -1)
    raw = raw_quadrupole(mol.atom_charges(), xyz, rr, dm)
    dispersion_energy = float(np.asarray(dispersion['energy']).item())
    total_gradient = grad + dispersion['gradient']
    return {'pyscf_version': pyscf.__version__, 'basis_map': basis, 'ecp_map': ecp,
            'nao': mol.nao, 'nelectron': mol.nelectron, 'converged': bool(mf.converged),
            'cycles': mf.cycles, 'scf_energy': float(energy),
            'dispersion_energy': dispersion_energy,
            'total_energy': float(energy + dispersion_energy),
            'gradient': total_gradient.tolist(), 'forces': (-total_gradient).tolist(),
            'scf_dipole': mf.dip_moment(dm=dm, unit='AU', origin=(0., 0., 0.), verbose=0).tolist(),
            'scf_quadrupole_raw': raw.tolist(),
            'scf_quadrupole_traceless_diagnostic': mf.quad_moment(dm=dm, unit='AU', origin=(0., 0., 0.), verbose=0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spice', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    with args.spice.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'md5').hexdigest()
    if checksum != MD5 or manifest['source_md5'] != checksum:
        raise ValueError('SPICE checksum mismatch')
    result = {'schema_version': 1, 'source_md5': checksum,
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'settings': manifest['oracle_settings'], 'records': []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.spice, 'r') as source:
        for entry in manifest['records']:
            for index in entry['conformers']:
                record = extract(source[entry['group']], index)
                if record['mapped_smiles'] != entry['mapped_smiles']:
                    raise ValueError('Manifest SMILES mismatch')
                record['pyscf'] = pin(record)
                result['records'].append(record)
                # Checkpoint separate from the final artifact: failed runs cannot masquerade as pins.
                args.output.with_suffix('.partial.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    args.output.with_suffix('.partial.json').replace(args.output)


if __name__ == '__main__':
    main()
