#!/usr/bin/env python3
"""Freeze source-independent CDIIS matrix sequences; no SCF/native comparison.

Small inputs use a seeded fixed-input panel. --molecular freezes complete
S/X/P/F sequences on retained whole-molecule geometries (no SCF needed).
Output is JSON with explicit full matrices, regardless of filename suffix.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import scipy.linalg
from pyscf import gto, lib
ROOT=Path(__file__).resolve().parent

def record(name, group, n=5, depth=6, channels=2, r=None, mode='', rollback=0,
           damp=0., shift=0., start=0, count=None, seed=19941, s=None, x=None):
    rng=np.random.default_rng(seed)
    if s is None:
        a=rng.normal(size=(n,n))*.08
        s=np.eye(n)+a@a.T
        w,v=scipy.linalg.eigh(s)
        x=v/np.sqrt(w)
    if r is not None: x=x[:,:r]
    if mode=='ao': x=None
    ps=[]
    for k in range(channels):
        q=rng.normal(size=(n,n))*(.2 if n<=32 else 1./n)
        ps.append(q@q.T)
    steps=[]
    fbase=None
    for i in range(count or depth+3):
        fs=[]
        for k in range(channels):
            a=rng.normal(size=(n,n))*(.17 if n<=32 else 1./n)
            fs.append((a+a.T)/2)
        if mode in ('dependent','zero','near'):
            if fbase is None: fbase=np.asarray(fs)
            fs=fbase.copy()+np.eye(n)*(i*.01)
            if mode=='zero': ps=[np.zeros((n,n)) for _ in ps]
            if mode=='near': fs=fbase.copy()*(1e-8 if i%2 else 2e-8)
        if mode=='molecular' and i==depth+1:
            fs=np.asarray(steps[-1]['f']).copy()
        if mode=='shared': ps[1]=ps[0].copy();fs[1]=fs[0].copy()
        if mode=='empty_beta': ps[1]=np.zeros((n,n))
        if mode=='empty_alpha': ps[0]=np.zeros((n,n))
        event=(1 if i==5 else 2 if i==10 else 0) if mode=='reset' else 0
        steps.append(dict(event=event,p=np.asarray(ps)[0].tolist() if channels==1 else np.asarray(ps).tolist(),
                          f=np.asarray(fs)[0].tolist() if channels==1 else np.asarray(fs).tolist()))
    return dict(name=name,group=group,depth=depth,rollback=rollback,damp=damp,shift=shift,
                start=start,channels=channels,s=s.tolist(),x=None if x is None else x.tolist(),steps=steps)

def small():
    out=[record('restricted','spins',depth=2,channels=1),record('coupled','spins'),
         record('empty_beta','empty',depth=8,mode='empty_beta',shift=.31),
         record('empty_alpha','empty',depth=2,mode='empty_alpha',shift=.31),
         record('shared','empty',mode='shared'),record('rectangular','rectangular',r=3,depth=2),
         record('ao','rectangular',mode='ao',depth=2),
         record('depth_one','history',depth=1,rollback=1),
         record('wrap_eight','history',depth=8),
         record('rollback','history',depth=6,rollback=2,count=15),
         record('start_reset_canonical','history',depth=2,start=2,mode='reset',count=13,shift=.3),
         record('damping','reuse',depth=2,damp=.27),
         record('damp_below','reuse',depth=2,damp=.999999e-6),
         record('damp_at','reuse',depth=2,damp=1e-6),
         record('restricted_shift','reuse',channels=1,depth=2,shift=.3)]
    for shift in (4e-5, 5e-5, 6e-5, 1e-4):
        out.append(record('joint_shift_'+str(shift),'reuse',depth=2,shift=shift))
    out.append(record('restricted_shift_cutoff','reuse',depth=2,channels=1,shift=1e-4))
    for mode in ('zero','dependent','near'):
        out.append(record(mode,'singular',depth=2,mode=mode))
    # Exactly representable AO products, orthogonal error directions and
    # cutoff-bracketing scales; the oracle records actual bordered spectra.
    for scale in (0., .4e-14, .5e-14, .6e-14, 1e-14, 2e-14):
        row=record('cutoff_'+str(scale),'singular',n=3,channels=1,depth=2,mode='ao',count=2)
        row['s']=np.eye(3).tolist()
        p=np.diag([1.,0.,0.]); f=np.zeros((3,3)); f[0,1]=f[1,0]=np.sqrt(scale/2)
        g=np.zeros((3,3)); g[0,2]=g[2,0]=np.sqrt(scale/2)
        row['steps']=[dict(event=0,p=p.tolist(),f=f.tolist()),dict(event=0,p=p.tolist(),f=g.tolist())]
        out.append(row)
    for channels in (1,2):
        row=record('exact_nonzero_'+str(channels),'singular',n=3,depth=2,channels=channels,count=5)
        row['s']=np.eye(3).tolist();row['x']=np.eye(3).tolist()
        row['steps']=[]
        for i in range(5):
            ps=[];fs=[]
            for k in range(channels):
                ps.append(np.diag([1.,0.,0.]))
                f=np.diag([float((k+1)*(i+1)),5.,9.]);f[0,1]=f[1,0]=.25*(k+1);fs.append(f)
            row['steps'].append(dict(event=0,p=(ps[0] if channels==1 else np.array(ps)).tolist(),f=(fs[0] if channels==1 else np.array(fs)).tolist()))
        out.append(row)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'inputs/gaussian_cdiis.bin')
    p.add_argument('--geometry-json',type=Path)
    p.add_argument('--threads',type=int,default=16)
    a=p.parse_args(); lib.num_threads(a.threads)
    rows=small()
    if a.geometry_json:
        rows=[]
        for i,g in enumerate(json.loads(a.geometry_json.read_text())):
            mol=gto.M(atom=list(zip(g['atomic_numbers'],g['coords_bohr'])),unit='Bohr',basis='def2-tzvppd',ecp='def2-tzvppd',charge=g.get('charge',0),spin=g.get('spin',0),verbose=0)
            if mol.nao!=g['nao']:raise ValueError('molecular AO count changed: '+g['name'])
            s=mol.intor('int1e_ovlp');w,v=scipy.linalg.eigh(s)
            x=v/np.sqrt(w)
            rows.append(record(g['name'],'molecular',n=mol.nao,s=s,x=x,seed=219+i,depth=8,count=10,mode='molecular'))
    a.output.write_text(json.dumps(dict(provenance='source-independent supplied full S/X/P/F; no SCF/native comparison',records=rows),separators=(',',':'))+'\n')
if __name__=='__main__': main()
