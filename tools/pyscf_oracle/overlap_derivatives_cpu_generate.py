#!/usr/bin/env python3
"""Independent CPU offline all-shell dS and frozen-W pins; PySCF/libcint, never used by tests."""
# Oracle: unmodified PySCF 2.15.1 grad/rhf.py get_ovlp/grad_elec and
# grad/uhf.py spin-summed response (Apache-2.0); libcint v6.2.0 src/g1e.c
# and src/autocode/grad1.c (Apache-2.0, Copyright 2013- Qiming Sun).
# Retained frozen inputs: dft/gaussian-overlap-derivatives-cuda d101e8c75;
# original generator SHA256 is bound in overlap_derivatives_cpu_provenance.json.
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import pyscf
from pyscf import gto, lib
from pin_gaussian_ecp import cartesian_scale

ROOT = Path(__file__).resolve().parents[2]

def packed(ip, loc):
    """Both independent bra/ket lanes; no translation projection."""
    out = []
    for a in range(len(loc)-1):
        for b in range(a+1):
            x, y = slice(loc[a],loc[a+1]), slice(loc[b],loc[b+1])
            out.append(np.concatenate((ip[:,x,y],ip[:,y,x].transpose(0,2,1))).ravel())
    return np.concatenate(out)

def shell_pulay(ip, w, loc):
    # PySCF grad/rhf.py:grad_elec -2*s1:dme0 for symmetric W.
    # Keep the two explicit ordered legs for signed nonsymmetric probes.
    return np.array([-np.einsum('xij,ij->x',ip[:,loc[a]:loc[a+1]],
                     (w+w.T)[loc[a]:loc[a+1]]) for a in range(len(loc)-1)])

def calculate(mol, w):
    scale = cartesian_scale(mol)
    c = mol.cart2sph_coeff()/scale[:,None]
    wc = c@w@c.T
    sc = -mol.intor('int1e_ipovlp_cart',comp=3)*scale[None,:,None]*scale[None,None,:]
    ss = -mol.intor('int1e_ipovlp_sph',comp=3)
    lc, ls = mol.ao_loc_nr(cart=True),mol.ao_loc_nr(cart=False)
    return wc,packed(sc,lc),packed(ss,ls),shell_pulay(sc,wc,lc),shell_pulay(ss,w,ls)

def molecule(z, xyz, charge, spin):
    ecp={gto.mole._symbol(n):gto.basis.load_ecp('def2-tzvppd',gto.mole._symbol(n)) for n in set(z) if n==53}
    return gto.M(atom=[(int(n),tuple(r)) for n,r in zip(z,xyz)],unit='Bohr',
                 basis='def2-tzvppd',ecp=ecp,charge=charge,spin=spin,verbose=0)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'tools/pyscf_oracle/pins/overlap_derivatives_cpu.bin')
    a=p.parse_args();assert pyscf.__version__=='2.15.1';lib.num_threads(1)
    methyl=[[.12,-.31,.09],[1.84,.38,-.84],[-.83,1.23,1.01],[-.15,-1.92,-1.15]]
    controls=[('water',[8,1,1],[[0,0,0],[1.41,1.09,-.22],[-1.28,1.13,.62]],0,0),
              ('water_cation',[8,1,1],[[0,0,0],[1.41,1.09,-.22],[-1.28,1.13,.62]],1,1),
              ('borane',[5,1,1,1],[[.1,.2,-.3],[1.5,.7,.2],[-.7,1.2,-.4],[.2,-1.6,.9]],0,0),
              ('methyl_bromide',[6,1,1,1,35],methyl+[[-1.15,-1.12,3.36]],0,0),
              ('methyl_iodide',[6,1,1,1,53],methyl+[[-1.29,-1.24,3.72]],0,0)]
    perf=json.loads((ROOT/'tools/pyscf_oracle/overlap_derivatives_cpu_geometry.json').read_text())
    controls.append(('spice_103147721_0',[r[0] for r in perf['atoms']],[r[1] for r in perf['atoms']],perf['charge'],perf['spin']))
    records=[]
    for name,z,xyz,charge,spin in controls:
        mol=molecule(z,xyz,charge,spin);n=mol.nao
        # Immutable, signed and nonsymmetric frozen W probe (Ha). Accepted-state
        # W creation is deliberately a separate capability; no SCF solve here.
        i,j=np.indices((n,n));w=.003*np.sin(.7*i+.31*j+.2)/(1+abs(i-j))
        wc,dc,ds,gc,gs=calculate(mol,w)
        assert np.max(abs(gc-gs))<1e-10 and np.max(abs(gs.sum(axis=0)))<1e-10
        records.append((name,z,xyz,mol,w,wc,dc,ds,gc,gs))
        print(name,mol.nbas,mol.nao_cart(),n,float(np.max(abs(gc-gs))),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('wb') as f:
        f.write(b'ATVOD001');f.write(struct.pack('<I',len(records)))
        for name,z,xyz,mol,w,wc,dc,ds,gc,gs in records:
            raw=name.encode();f.write(struct.pack('<I',len(raw)));f.write(raw)
            f.write(struct.pack('<6i',mol.natm,mol.nao_cart(),mol.nao,mol.nbas,mol.charge,mol.spin))
            f.write(np.asarray(z,dtype='<i4').tobytes());f.write(np.asarray(xyz,dtype='<f8').tobytes())
            for arr in [w,wc]:f.write(np.asarray(arr,dtype='<f8').tobytes())
            f.write(struct.pack('<2Q',dc.size,ds.size))
            for arr in [dc,ds,gc,gs]:f.write(np.asarray(arr,dtype='<f8').tobytes())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    src=Path(pyscf.__file__).parent;cint=Path('/root/data/dft-loop/oracle-src/libcint-v6.2.0')
    meta=dict(schema=1,pyscf=pyscf.__version__,libcint='6.2.0',binary_sha256=sha(a.output),
              generator_sha256=sha(Path(__file__)),basis='def2-tzvppd',ecp='I: def2-ECP, 28 cores',
              units='Bohr; dS Bohr^-1; frozen W Ha; shell Pulay Ha/Bohr',
              convention='dS=-int1e_ipovlp; both legs independent; -W:dS before atom scatter',
              normalization='raw ATV Cartesian = D * PySCF Cartesian; C=PySCF.cart2sph/D',
              w_kind='signed nonsymmetric frozen probe, no accepted-state W/SCF qualification',
              order='canonical shell pairs a>=b; [center,xyz,AO_a,AO_b], C order',
              source_sha256={f:sha(src/f) for f in ['grad/rhf.py','grad/uhf.py','gto/mole.py','lib/libcgto.so','lib/deps/lib/libcint.so']},
              libcint_sha256={f:sha(cint/f) for f in ['src/g1e.c','src/autocode/grad1.c','LICENSE']},
              input_sha256=sha(ROOT/'tools/pyscf_oracle/overlap_derivatives_cpu_geometry.json'),
              cases=[dict(name=r[0],natm=r[3].natm,ncart=r[3].nao_cart(),nsph=r[3].nao,nbas=r[3].nbas,
                          pairs=r[3].nbas*(r[3].nbas+1)//2,charge=r[3].charge,spin=r[3].spin) for r in records])
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
