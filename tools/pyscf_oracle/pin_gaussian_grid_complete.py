#!/usr/bin/env python3
"""Offline complete-grid fixed-density pins and separately timed PySCF primitive.

Tests consume the binary files; they never execute this script or PySCF.
Regenerate: python pin_gaussian_grid_complete.py --generate
Timing only (same binary inputs as C++): python pin_gaussian_grid_complete.py --time
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
import platform

import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.dft import gen_grid, radi

ROOT = Path(__file__).resolve().parent
NAMES = ('water', 'water-cation', 'iodomethane')


def molecule(name, atoms):
    return gto.M(atom=atoms, unit='Bohr', basis='def2-tzvppd',
                 ecp={'I': 'def2-svp'} if name == 'iodomethane' else {},
                 charge=int(name == 'water-cation'), spin=int(name == 'water-cation'),
                 verbose=0)


def evaluate(mol, coords, weights, dm, full_ao=None):
    # Match the native 128-point blocked contraction, with the reference
    # eval_rho hermi=1/with_lapl=False path (numint.py lines 187-224).
    ng = len(coords)
    raw = np.empty((2, 5, ng))
    for g in range(0, ng, 128):
        ao = dft.numint.eval_ao(mol, coords[g:g+128], deriv=2)
        if full_ao is not None:
            full_ao[:, g:g+128, :] = ao
        for spin in range(2):
            raw[spin, :, g:g+128] = dft.numint.eval_rho(
                mol, ao, dm[spin], xctype='MGGA', hermi=1, with_lapl=False)
    sigma = np.array([np.einsum('dg,dg->g', raw[a, 1:4], raw[b, 1:4])
                      for a, b in ((0, 0), (0, 1), (1, 1))])
    pop = raw[:, 0] @ weights
    return np.concatenate((raw.ravel(), sigma.ravel(), pop))


def read(name):
    with (ROOT / 'pins' / f'gaussian_complete_{name}.bin').open('rb') as f:
        magic, na, n, ng = struct.unpack('<8sIII', f.read(20))
        assert magic == b'ATVXCG02'
        atoms = [struct.unpack('<I3d', f.read(28)) for _ in range(na)]
        points = np.fromfile(f, '<f8', ng*6).reshape(ng, 6)
        dm = np.fromfile(f, '<f8', 2*n*n).reshape(2, n, n)
        ref = np.fromfile(f, '<f8', 13*ng+2)
        return molecule(name, [(z, (x, y, zc)) for z, x, y, zc in atoms]), points, dm, ref


def generate(name):
    old = json.loads((ROOT / 'pins/gaussian_xc_density.json').read_text())
    geometry = (json.loads((ROOT / 'inputs/spice_grid_geometries.json').read_text())['iodomethane']
                if name == 'iodomethane' else old['atoms'])
    mol = molecule(name, geometry)
    grid = dft.gen_grid.Grids(mol)
    grid.level = 3
    grid.radi_method = radi.treutler_ahlrichs
    grid.prune = gen_grid.nwchem_prune
    grid.radii_adjust = radi.treutler_atomic_radii_adjust
    grid.atomic_radii = radi.BRAGG_RADII
    grid.becke_scheme = gen_grid.original_becke
    grid.alignment = 1
    grid.build(sort_grids=False)
    keep = np.abs(grid.weights) > 1e-30
    coords, weights = grid.coords[keep], grid.weights[keep]
    points = np.column_stack((coords, weights, grid.atm_idx[keep], grid.quadrature_weights[keep]))
    if name == 'iodomethane':
        # Fixed positive semidefinite, off-diagonal control; no SCF solve.
        # Both backends and the timed oracle consume these exact matrices.
        u = np.sin(np.arange(mol.nao)+.7)
        a = np.diag(np.linspace(.01, .03, mol.nao)) + .002*np.outer(u, u)
        dm = np.array([a, .73*a])
    else:
        dm = np.array(next(c['density_matrices'] for c in old['cases']
                           if c['name'] == ('H2O+' if name == 'water-cation' else 'H2O') and c['kind'] == 'physical'))
    dm = .5*(dm + dm.transpose(0, 2, 1))
    ref = evaluate(mol, coords, weights, dm)
    path = ROOT / 'pins' / f'gaussian_complete_{name}.bin'
    with path.open('wb') as f:
        f.write(struct.pack('<8sIII', b'ATVXCG02', mol.natm, mol.nao, len(coords)))
        for z, xyz in zip(mol.elements, mol.atom_coords()):
            f.write(struct.pack('<I3d', gto.charge(z), *xyz))
        f.write(points.astype('<f8').tobytes())
        f.write(dm.astype('<f8').tobytes())
        f.write(ref.astype('<f8').tobytes())
    root = Path(pyscf.__file__).parent
    metadata = dict(pyscf_version=pyscf.__version__, numpy_version=np.__version__,
        name=name, geometry=geometry, units='Hartree atomic units; Bohr coordinates',
        density='existing physical RHF/UHF water pins; deterministic PSD iodomethane (no SCF)',
        basis='def2-tzvppd', ecp='def2-svp' if name == 'iodomethane' else None,
        nao=mol.nao, points=len(coords), ao_order=mol.ao_labels(),
        basis_sha256=hashlib.sha256(json.dumps(mol._basis, sort_keys=True).encode()).hexdigest(),
        ecp_sha256=hashlib.sha256(json.dumps(mol._ecp, sort_keys=True).encode()).hexdigest(),
        density_sha256=hashlib.sha256(dm.astype('<f8').tobytes()).hexdigest(),
        settings='level=3; treutler_ahlrichs; nwchem_prune; original_becke; Treutler radii adjustment; abs(w)>1e-30; no density pruning; unsorted; alignment=1',
        algorithm='eval_ao deriv=2; eval_rho MGGA hermi=1 with_lapl=False; blocks=128; both spin matrices',
        format='ATVXCG02; little endian u32 natom,nao,ng; atoms u32 Z,f64 xyz; f64 points[ng,6] xyz,weight,parent,volume; f64 dm[2,nao,nao] row-major (symmetric); f64 raw[2,5,ng],sigma[3,ng],pop[2]',
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256={p: hashlib.sha256((root/p).read_bytes()).hexdigest()
                       for p in ('dft/numint.py', 'dft/gen_grid.py', 'dft/radi.py', 'lib/gto/grid_ao_drv.c', 'lib/dft/nr_numint.c',
                                 'lib/numpy_helper.py', 'lib/np_helper/npdot.c')})
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(name, 'nao', mol.nao, 'points', len(coords), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--time', action='store_true')
    args = parser.parse_args()
    lib.num_threads(1)
    for name in NAMES:
        if args.generate:
            generate(name)
        if args.time:
            mol, points, dm, ref = read(name)
            setup = time.perf_counter()
            full_ao = np.empty((10, len(points), mol.nao))
            setup_ms = 1000*(time.perf_counter()-setup)
            trials = []
            for trial in range(4):
                start = time.perf_counter()
                actual = evaluate(mol, points[:, :3], points[:, 3], dm, full_ao)
                error = float(np.max(np.abs(actual-ref)))
                assert np.isfinite(full_ao).all() and np.isfinite(actual).all() and error <= 1e-8, (name, error)
                trials.append(1000*(time.perf_counter()-start))
            print('PYSCF_COMPLETE_GRID=' + json.dumps(dict(name=name, threads=lib.num_threads(), host=platform.node(), machine=platform.machine(),
                  version=pyscf.__version__, ao_workspace_setup_ms=setup_ms, cold_ms=trials[0]+setup_ms, warm_ms=trials[1:],
                  best_of_three_ms=min(trials[1:]), max_error=error)), flush=True)


if __name__ == '__main__':
    main()
