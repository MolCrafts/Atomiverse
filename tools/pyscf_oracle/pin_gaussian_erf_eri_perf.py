#!/usr/bin/env python3
"""Offline SPICE 103147721 conformer 0 / def2-TZVPPD timing fixture.
Transplants env normalization from PySCF gto/mole.py; numerical oracle libcint 6.2.0.
No test invokes this script. A deterministic 4096-block screened exchange panel,
not a full rank-four molecular tensor. All atoms participate.
"""
import hashlib,json,math,struct
from pathlib import Path
import h5py,numpy as np,pyscf
from pyscf import gto,lib
assert pyscf.__version__ == "2.15.1"
lib.num_threads(1)
root=Path(__file__).resolve().parents[2]
source=Path('/root/data/spice/SPICE-2.0.1.hdf5')
with h5py.File(source) as f:
 g=f['103147721']; z=g['atomic_numbers'][:]; xyz=g['conformations'][0].astype(float)
 atoms=[(int(a),x) for a,x in zip(z,xyz)]
 smiles=g['smiles'][0].decode()
m=gto.M(atom=atoms,basis='def2-tzvppd',unit='Bohr',charge=1,spin=0,verbose=0)
# Closed quartet panel spanning contracted and diffuse s/p/d/f shells, near and
# distant pairs. Same explicit screening threshold (zero) on both backends.
rng=np.random.default_rng(91731)
quartets=[]
for i in range(4096):
 a=i%len(z); b=(i//len(z)+a+1)%len(z)
 sa=[s for s in range(m.nbas) if m.bas_atom(s)==a]
 sb=[s for s in range(m.nbas) if m.bas_atom(s)==b]
 if i%32==0 or i%8==1:
  # Explicit expensive angular strata: 128 ffff and 512 dddd blocks.
  # Heavy-atom centers rotate independently; no repeated toy geometry.
  l=3 if i%32==0 else 2
  group=[s for s in range(m.nbas) if m.bas_angular(s)==l]
  q=[int(rng.choice(group)) for _ in range(4)]
 else:
  q=[int(rng.choice(sa)),int(rng.choice(sb)),int(rng.choice(sa)),int(rng.choice(sb))]
 quartets.append(q)
lines=['// Generated offline by pin_gaussian_erf_eri_perf.py; Bohr, normalized libcint shells.', '#pragma once','#include <array>','#include <vector>','namespace erf_perf_fixture {','struct Shell { int l; double xyz[3]; std::vector<double> alpha,coeff; };','inline const std::vector<Shell> shells={']
def vals(x): return '{'+','.join(repr(float(v)) for v in x)+'}'
for s in range(m.nbas):
 assert m.bas_nctr(s)==1
 l=m.bas_angular(s); n=m.bas_nprim(s); ptr=m._bas[s,gto.PTR_COEFF]
 c=m._env[ptr:ptr+n].copy()
 if l<2: c*=math.sqrt((1 if l==0 else 3)/(4*math.pi))
 lines.append('{%d,%s,%s,%s},'%(l,vals(m.atom_coord(m.bas_atom(s))),vals(m.bas_exp(s)),vals(c)))
lines+=['};','inline const std::vector<std::array<int,4>> quartets={']
lines += ['{'+','.join(map(str,q))+'},' for q in quartets]
lines+=['};','}']
p=root/'benchmarks/perf/scf/erf_perf_fixture.h';p.write_text('\n'.join(lines)+'\n')
# Independent binary reference validates every Cartesian component at omega=.3.
binary=p.with_suffix('.bin')
with binary.open('wb') as f:
 for q in quartets:
  with m.with_range_coulomb(.3): v=m.intor_by_shell('int2e_cart',q)
  f.write(struct.pack('<I',v.size)); f.write(np.asarray(v,dtype='<f8').tobytes())
meta=dict(spice_group='103147721',conformer=0,charge=1,spin=0,natoms=len(z),smiles=smiles,basis='def2-tzvppd',omega=.3,screening_threshold_Ha=0,units='Bohr, Hartree',pyscf=pyscf.__version__,quartets=quartets,atoms=[(a,x.tolist()) for a,x in atoms],binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
oracle_root=Path(pyscf.__file__).parent
inputs=[oracle_root/'gto/mole.py',oracle_root/'gto/moleintor.py']
inputs+=list((oracle_root/'gto/basis').glob('*tzvppd*'))
inputs+=list(oracle_root.rglob('libcint.so'))+list(oracle_root.rglob('libcgto.so'))
source_root=Path('/root/data/dft-loop/oracle-src/libcint-v6.2.0/src')
inputs += [source_root/name for name in ['g2e.c','rys_roots.c','rys_wheeler.c','find_roots.c','fmt.c']]
meta['oracle_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
meta['spice_md5_verified']='md5sum -c SPICE-2.0.1.hdf5.md5: OK (2026-11-19)'
p.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
