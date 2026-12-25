#!/usr/bin/env python3
"""Offline PySCF 2.15.1/libxc pins for bounded complete-XC qualification.

The 50-atom geometry is the retained SPICE 2.0.1 group 85856655 conformer 0.
No SCF, NLC or dispersion: identical deterministic symmetric spin densities.
Tests and native benchmarks only read the binary; they never invoke Python.
PySCF dft/numint.py and grad/rks.py (Apache-2.0) supply the independent run.
"""
import hashlib
import json
from pathlib import Path
import struct
import time
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.dft import radi, gen_grid

ROOT = Path(__file__).resolve().parent

def main():
    lib.num_threads(16)
    source = ROOT/'inputs/wb97m_d3bj_cuda_spice.json'
    record = json.loads(source.read_text())['cases'][0]
    mol = gto.M(atom=list(zip(record['atomic_numbers'], record['positions_bohr'])),
                unit='Bohr', basis='def2-tzvppd', verbose=0)
    grid = dft.gen_grid.Grids(mol)
    grid.level = 3
    grid.radi_method = radi.treutler_ahlrichs
    grid.prune = gen_grid.nwchem_prune
    grid.radii_adjust = radi.treutler_atomic_radii_adjust
    grid.atomic_radii = radi.BRAGG_RADII
    grid.becke_scheme = gen_grid.original_becke
    grid.alignment = 1
    grid.build(sort_grids=False)
    keep = np.abs(grid.weights)>1e-30
    points = np.column_stack((grid.coords[keep],grid.weights[keep],grid.atm_idx[keep],grid.quadrature_weights[keep]))
    grid.coords=points[:,:3].copy(); grid.weights=points[:,3].copy();grid.non0tab=None
    n=mol.nao
    u=np.sin(np.arange(n)+.7)
    a=np.eye(n)*.01+.00001*np.outer(u,u)
    dm=np.array([a,.73*a])
    ni=dft.numint.NumInt()
    times=[]
    for trial in range(4):
        start=time.perf_counter()
        _,energy,v=ni.nr_uks(mol,grid,'wb97m-v',dm,max_memory=2000)
        times.append(time.perf_counter()-start)
        print('PYSCF_TILED_XC',trial,times[-1],energy,flush=True)
    path=ROOT/'pins/gaussian_xc_tiled_spice.bin'
    with path.open('wb') as f:
        f.write(struct.pack('<8sIII',b'ATVTILE1',mol.natm,n,len(points)))
        for z,xyz in zip(mol.atom_charges(),mol.atom_coords()): f.write(struct.pack('<I3d',int(z),*xyz))
        for x in (points,dm,np.array([energy]),v): np.asarray(x,dtype='<f8').tofile(f)
    root=Path(pyscf.__file__).parent
    meta=dict(pyscf=pyscf.__version__,libxc=dft.libxc.__version__,basis='def2-tzvppd',nlc=False,
        xc='wb97m-v',natom=mol.natm,nao=n,points=len(points),threads=lib.num_threads(),
        grid='complete level3 Treutler/NWChem/original Becke; abs(w)>1e-30; unsorted; alignment=1',
        density='alpha=.01 I+.00001 outer(sin(i+.7)); beta=.73 alpha; no SCF',
        geometry_source=source.name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_files={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ('dft/numint.py','grad/rks.py','dft/gen_grid.py')},
        format='ATVTILE1; u32 natom,nao,ng; atoms u32 Z,f64 xyz; f64 points[ng,6]; dm[2,n,n]; E; V[2,n,n]',
        units='Bohr,Hartree',sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2),flush=True)
    print('PYSCF_TIMING='+json.dumps(dict(cold_s=times[0],warm_s=times[1:],threads=lib.num_threads())),flush=True)

if __name__=='__main__': main()
