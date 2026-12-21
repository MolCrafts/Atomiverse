#!/usr/bin/env python3
"""Offline five-matrix fixed-density SPICE J/K oracle; never called by tests."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time
import h5py
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.scf import hf

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--spice', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--threads', type=int, default=8)
a = p.parse_args()
checksum = hashlib.file_digest(a.spice.open('rb'), 'md5').hexdigest()
if checksum != 'bfba2224b6540e1390a579569b475510':
    raise ValueError('SPICE checksum mismatch')
lib.num_threads(a.threads)
with h5py.File(a.spice, 'r') as source:
    group = source['135046734']
    z = group['atomic_numbers'][:]
    xyz = group['conformations'][0].astype(float)
    assert group['conformations'].attrs['units'] == 'bohr'
    smiles = group['smiles'][0].decode()
mol = gto.M(atom=list(zip(map(int,z), xyz)), unit='Bohr',
            basis='def2-tzvppd', cart=False, spin=0, charge=0, verbose=0)
s = mol.intor_symmetric('int1e_ovlp')
i = np.arange(mol.nao)[:,None]+1
t = np.arange(5)[None,:]+1
def density(phase):
    c = np.sin(i*t*.173+phase)/np.sqrt(mol.nao)
    d = c@c.T
    return d*(mol.nelectron/2/np.einsum('ij,ji',d,s))
pa,pb = density(.2),density(.9)
# Same complete calls as the CPU/CUDA unit, no density fitting or SCF.
def complete():
    j,_ = hf.get_jk(mol,pa+pb,with_k=False)
    _,k = hf.get_jk(mol,np.array([pa,pb]),with_j=False)
    _,lr = hf.get_jk(mol,np.array([pa,pb]),with_j=False,omega=.3)
    return [j,*k,*lr]
timings=[]
for trial in range(4):
    start=time.perf_counter()
    result=complete()
    timings.append(time.perf_counter()-start)
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('wb') as out:
    out.write(b'ATVJK001')
    out.write(struct.pack('<II',len(z),mol.nao))
    for number,position in zip(z,xyz):
        out.write(struct.pack('<I3d',int(number),*position))
    for matrix in [pa,pb,*result]:
        out.write(np.asarray(matrix,dtype='<f8').tobytes(order='C'))
root=Path(pyscf.__file__).parent
sources=[Path(__file__),Path(hf.__file__),root/'scf/_vhf.py',root/'lib/vhf/nr_direct.c',root/'lib/vhf/nr_direct_dot.c']
a.output.with_suffix('.json').write_text(json.dumps(dict(
    pyscf=pyscf.__version__,source_md5=checksum,source_group='135046734',conformer=0,
    mapped_smiles=smiles,atomic_numbers=z.tolist(),atoms_bohr=xyz.tolist(),
    basis='def2-tzvppd',nao=mol.nao,omega=.3,charge=0,spin=0,
    format='ATVJK001; little endian uint32 natom,nao; (uint32 Z,3 float64 Bohr)*natom; seven C-order float64 matrices: Pa,Pb,J,Ka,Kb,La,Lb',
    units='Hartree matrices, Bohr geometry',density_recipe='pin_gaussian_jk_erf.py; each spin Tr(P S)=nelectron/2',
    timings=dict(threads=a.threads,cold_s=timings[0],warm_s=timings[1:],best_warm_s=min(timings[1:]),scope='offline oracle host; not matched A100 host speed evidence'),
    sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    output_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()),indent=2)+'\n')
print(mol.nao,timings,flush=True)
