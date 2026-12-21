"""Offline full level-3 H2O/H2O+ XC matrices using existing frozen grid pins."""
import hashlib
import json
from pathlib import Path
import numpy as np
from pyscf import dft, lib
import pyscf
from pin_gaussian_grid_complete import read

lib.num_threads(8)
outdir = Path(__file__).resolve().parents[2] / 'tests/cuda/scf/data'
for name in ('water', 'water-cation'):
    mol, points, dm, _ = read(name)
    grid = dft.gen_grid.Grids(mol)
    grid.coords = points[:, :3].copy()
    grid.weights = points[:, 3].copy()
    ni = dft.numint.NumInt()
    restricted = name == 'water'
    if restricted:
        _, energy, v = ni.nr_rks(mol, grid, 'wb97m-v', dm.sum(axis=0))
    else:
        _, energy, v = ni.nr_uks(mol, grid, 'wb97m-v', dm)
    path = outdir / f'wb97m_xc_{name}.bin'
    with path.open('wb') as f:
        np.asarray([mol.natm, mol.nao, len(points)], dtype='<i4').tofile(f)
        np.asarray(mol.atom_charges(), dtype='<i4').tofile(f)
        arrays = [mol.atom_coords(), grid.coords, grid.weights, dm[0]]
        if not restricted:
            arrays.append(dm[1])
        arrays.extend([np.asarray([energy]), v])
        for a in arrays:
            np.asarray(a, dtype='<f8').tofile(f)
    meta = dict(pyscf=pyscf.__version__, libxc=dft.libxc.__version__,
                basis='def2-tzvppd', grid_level=3, nlc=False,
                xc='wb97m-v', dispersion=None, units='Bohr, Hartree',
                restricted=restricted, natom=mol.natm, nao=mol.nao,
                ng=len(points), source=f'tools/pyscf_oracle/pins/gaussian_complete_{name}.bin',
                source_sha256=hashlib.sha256((Path(__file__).parent / 'pins' /
                    f'gaussian_complete_{name}.bin').read_bytes()).hexdigest(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(name, energy, meta['ng'])
