"""Offline complete-XC benchmark pins; tests never import PySCF or SPICE."""
import hashlib
import json
import os
from pathlib import Path
import time
import h5py
import numpy as np
import pyscf
from pyscf import dft, gto, lib

lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
source = Path('/root/data/spice/SPICE-2.0.1.hdf5')
out = Path(__file__).resolve().parents[2] / 'tests/cuda/scf/data/wb97m_xc_bench.bin'
with h5py.File(source) as f:
    key = next(k for k in f if len(f[k]['atomic_numbers']) == 20
               and 'PubChem' in str(f[k]['subset'][()])
               and set(f[k]['atomic_numbers'][:]) <= {1, 6, 7, 8, 9}
               and sum(f[k]['atomic_numbers'][:]) % 2 == 0)
    group = f[key]
    z = group['atomic_numbers'][:].astype(np.int32)
    xyz = group['conformations'][0].astype(np.float64)
mol = gto.M(atom=[(int(a), r) for a, r in zip(z, xyz)], unit='Bohr',
            basis='def2-tzvppd', verbose=0)
grid = dft.gen_grid.Grids(mol)
grid.level = 0  # complete, unpruned-by-density throughput grid
# Freeze exact quadrature, including signed weights, in the offline fixture.
grid.alignment = 1
grid.build(sort_grids=False)
dm = dft.RKS(mol).get_init_guess(key='minao')
ni = dft.numint.NumInt()
def evaluate():
    return ni.nr_rks(mol, grid, 'wb97m-v', dm)
# Pin the unmodified PySCF entry independently of the timing cache.
_, energy, v = evaluate()
# PySCF numint.py nr_rks MGGA consumes ao_deriv=1. Cache exactly its
# block_loop outputs at setup so both timing paths start from resident AOs.
blocks = [tuple(None if x is None else x.copy(order='K') for x in block)
          for block in ni.block_loop(mol, grid, mol.nao, 1)]
ni.block_loop = lambda *args, **kwargs: iter(blocks)
start = time.perf_counter()
evaluate()
cold = time.perf_counter() - start
warm = []
for _ in range(3):
    start = time.perf_counter()
    evaluate()
    warm.append(time.perf_counter() - start)
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('wb') as f:
    np.array([len(z), mol.nao, len(grid.weights)], dtype='<i4').tofile(f)
    z.astype('<i4').tofile(f)
    for a in (xyz, grid.coords, grid.weights, dm/2, np.array([energy]), v):
        np.asarray(a, dtype='<f8').tofile(f)
meta = dict(source_group=key, conformer=0, source='SPICE-2.0.1',
            basis='def2-tzvppd', pyscf=pyscf.__version__, libxc=dft.libxc.__version__,
            xc='wb97m-v', nlc=False, dispersion=None, grid_level=0,
            density='minao frozen, restricted; one spin = dm/2',
            units='Bohr, Hartree', natom=len(z), nao=mol.nao, ng=len(grid.weights),
            pyscf_cold_s=cold, pyscf_best_warm_s=min(warm),
            timing_boundary='cached AOs through density, XC energy and matrix assembly',
            source_md5='bfba2224b6540e1390a579569b475510',
            threads=lib.num_threads(), sha256=hashlib.sha256(out.read_bytes()).hexdigest())
out.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n')
print(meta)
