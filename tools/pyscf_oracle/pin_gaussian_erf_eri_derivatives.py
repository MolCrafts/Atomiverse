#!/usr/bin/env python3
"""Offline libcint/PySCF shell-center derivative pins. Never called by tests.

PySCF 2.15.1 grad/rhf.py get_jk/grad_elec, Apache-2.0, PySCF Developers:
-nabla on the first AO is its nuclear-center derivative. Four equivalent AO
legs for a real symmetric density give the UNSCALED shell response below.
No native atom-ownership code or finite differences participate in this oracle.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import time
import numpy as np
import pyscf
from pyscf import gto, lib
from pyscf.grad import rhf


def response(mol, pa, pb, omega=.3):
    total = pa + pb
    vj, vk = rhf.get_jk(mol, np.array([total, pa, pb]))
    with mol.with_range_coulomb(omega):
        _, lr = rhf.get_jk(mol, np.array([pa, pb]))
    loc = mol.ao_loc_nr()
    legs = [(vj[0], total), (vk[1], pa), (vk[2], pb), (lr[0], pa), (lr[1], pb)]
    return np.array([[4*np.einsum('xij,ij->x', v[:,i:j], d[i:j])
                      for i, j in zip(loc[:-1], loc[1:])] for v, d in legs])


def molecule(angular, elements=None):
    xyz = [[.1,-.2,.3],[.8,.1,-.4],[-.2,.6,.5],[.3,-.5,.9]]
    elements = elements or ['H']*4
    atoms = [(f'{z}{i}', r) for i, (z, r) in enumerate(zip(elements, xyz))]
    basis = {}
    for i, l in enumerate(angular):
        if elements[i] == 'H':
            basis[atoms[i][0]] = [[l, [.4,.7], [1.2,.3]]]
        else:
            rows = [s for s in gto.basis.load('def2-tzvppd', elements[i]) if s[0] == l]
            basis[atoms[i][0]] = [rows[-1]]
    return gto.M(atom=atoms, unit='Bohr', basis=basis, spin=sum(gto.charge(z) for z in elements)%2, verbose=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('tools/pyscf_oracle/pins/eri_derivatives.bin'))
    p.add_argument('--spice-output', type=Path, default=Path('tools/pyscf_oracle/pins/eri_derivatives_spice.bin'))
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--water-only', action='store_true', help='write separate complete water/cation/motion unit pins; skip SPICE')
    a = p.parse_args()
    assert pyscf.__version__ == '2.15.1'
    lib.num_threads(a.threads)
    records = []
    def density(mol, phase):
        i = np.arange(mol.nao)[:,None]+1; t = np.arange(3)[None,:]+1
        c = np.sin(i*t*.173+phase)/np.sqrt(mol.nao)
        return c@c.T
    for index, angular in enumerate(itertools.combinations_with_replacement(range(4), 4)):
        mol = molecule(angular)
        records.append((f'class_{index}', mol, density(mol,.2), density(mol,.9), [(0,1,2,3)]))
    mol = molecule([0,1,2,3], ['B','Br','I','B'])
    records.append(('B_Br_I', mol, density(mol,.2), density(mol,.9), [(0,1,2,3)]))
    # Independent original-density and signed/shared/empty controls use identical
    # shell data, with exact zero and negative occupation weights retained.
    mol = molecule([0,1,2,3]); pa,pb=density(mol,.2),density(mol,.9)
    records += [('shared',mol,pa,pa,[]),('empty',mol,pa,np.zeros_like(pa),[]),
                ('signed',mol,pa-2*pb,pb-pa,[])]
    permutations = [(0,1,2,3),(1,0,2,3),(0,1,3,2),(1,0,3,2),
                    (2,3,0,1),(3,2,0,1),(2,3,1,0),(3,2,1,0)]
    records.append(('permutations',mol,pa,pb,permutations))
    # Cartesian and coincident shell identities remain distinct pre-scatter.
    cart=mol.copy();cart.cart=True
    records.append(('cartesian',cart,density(cart,.2),density(cart,.9),[]))
    coincident=mol.copy();coincident.set_geom_(np.repeat([[.1,-.2,.3]],4,axis=0),unit='Bohr')
    records.append(('coincident',coincident,pa,pb,[]))
    if a.water_only:
        atoms=[('O',(0.,0.,0.)),('H',(1.41,1.09,-.22)),('H',(-1.28,1.13,.62))]
        water=gto.M(atom=atoms,unit='Bohr',basis='def2-tzvppd',verbose=0)
        cation=gto.M(atom=atoms,unit='Bohr',basis='def2-tzvppd',charge=1,spin=1,verbose=0)
        def occupied(mol,phase,electrons):
            d=density(mol,phase);return d*electrons/np.einsum('ij,ji',d,mol.intor_symmetric('int1e_ovlp'))
        wa,wb=occupied(water,.2,5),occupied(water,.9,5)
        ca,cb=occupied(cation,.2,5),occupied(cation,.9,4)
        translated=water.copy();translated.set_geom_(water.atom_coords()+1.7,unit='Bohr')
        moved=water.copy();xyz=water.atom_coords();xyz[1,0]+=.2;moved.set_geom_(xyz,unit='Bohr')
        records=[('water',water,wa,wb,[]),('water-cation',cation,ca,cb,[]),
                 ('translated-water',translated,wa,wb,[]),('moved-water',moved,wa,wb,[])]
    def write(path, rows):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as out:
            out.write(b'ATVDER01');out.write(struct.pack('<I',len(rows)))
            def uint(x): out.write(struct.pack('<I',int(x)))
            def floats(x): out.write(np.asarray(x,dtype='<f8').tobytes())
            for name,mol,pa,pb,quartets in rows:
                encoded=name.encode();uint(len(encoded));out.write(encoded)
                uint(mol.nbas);uint(mol.nao);uint(not mol.cart)
                for sh in range(mol.nbas):
                    assert mol.bas_nctr(sh)==1
                    l,n=mol.bas_angular(sh),mol.bas_nprim(sh)
                    coeff=mol._env[mol._bas[sh,gto.PTR_COEFF]:][:n].copy()
                    if l<2: coeff*=math.sqrt((1 if l==0 else 3)/(4*math.pi))
                    uint(l);uint(n);floats(mol.atom_coord(mol.bas_atom(sh)));floats(mol.bas_exp(sh));floats(coeff)
                floats(pa);floats(pb)
                samples=[]
                for trial in range(4):
                    start=time.perf_counter();ref=response(mol,pa,pb);samples.append(time.perf_counter()-start)
                floats(ref)
                uint(len(quartets)*2)
                for q in quartets:
                    for omega in [0.,.3]:
                        for x in q:uint(x)
                        floats([omega])
                        centers=[]
                        for c in range(4):
                            order=[c]+[i for i in range(4) if i!=c]
                            # Move derivative center into the first AO, preserving
                            # an allowed ERI permutation, then restore AO axes.
                            order=permutations[[0,1,4,5][c]]
                            qq=tuple(q[i] for i in order)
                            with mol.with_range_coulomb(omega):
                                block=-mol.intor_by_shell('int2e_ip1_cart',qq,comp=3)
                            centers.append(block.transpose([0]+[1+order.index(i) for i in range(4)]))
                        flat=np.array(centers).ravel();uint(flat.size);floats(flat)
                yield dict(name=name,nbas=mol.nbas,nao=mol.nao,cart=mol.cart,
                           ao_order=mol.ao_labels(),ao_loc=mol.ao_loc_nr().tolist(),
                           atoms_bohr=mol.atom_coords().tolist(),basis=mol._basis,
                           pyscf_cold_s=samples[0],pyscf_warm_s=samples[1:])
    metadata=list(write(a.output,records))
    # Reuse the existing checked-in SPICE 135046734/0 geometry and exact Pa/Pb.
    # No HDF5 dependency or SCF solve in this fixture expansion.
    jk=Path(__file__).parent/'pins/gaussian_jk_spice.bin'
    if a.water_only:
        a.output.with_suffix('.json').write_text(json.dumps(dict(pyscf=pyscf.__version__,threads=a.threads,records=metadata,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),output_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()),indent=2)+'\n')
        return
    with jk.open('rb') as f:
        assert f.read(8)==b'ATVJK001'
        natom,n=struct.unpack('<II',f.read(8));atoms=[]
        for _ in range(natom):
            z=struct.unpack('<I',f.read(4))[0];xyz=struct.unpack('<3d',f.read(24));atoms.append((z,xyz))
        pa=np.frombuffer(f.read(n*n*8),dtype='<f8').reshape(n,n).copy()
        pb=np.frombuffer(f.read(n*n*8),dtype='<f8').reshape(n,n).copy()
    mol=gto.M(atom=atoms,unit='Bohr',basis='def2-tzvppd',verbose=0)
    assert mol.nao==n and natom==20
    spice=list(write(a.spice_output,[('SPICE_135046734_conf0_def2TZVPPD',mol,pa,pb,[])]))
    root=Path(pyscf.__file__).parent
    paths=[Path(__file__),Path(rhf.__file__),root/'grad/uhf.py',root/'grad/rks.py',root/'grad/uks.py',jk]
    source=Path('/root/data/dft-loop/oracle-src/libcint-v6.2.0/src')
    paths += [source/name for name in ['g2e.c','cint2e.c','autocode/grad2.c']]
    provenance=dict(pyscf=pyscf.__version__,threads=a.threads,units='Bohr; Hartree/Bohr',
                    response='unscaled complete shell J,Ka,Kb,erfKa,erfKb; real symmetric densities; multiply .5*J-.5*(.15*(Ka+Kb)+.85*(erfKa+erfKb)) for two-electron gradient',
                    block_order='center,axis,ia,ib,ic,id; Cartesian; -int2e_ip1 with center permutations',
                    source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
                    records=metadata,spice=spice,output_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [a.output,a.spice_output]})
    a.output.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':main()
