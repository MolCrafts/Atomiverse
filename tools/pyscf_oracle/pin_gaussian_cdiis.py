#!/usr/bin/env python3
"""Offline fixed-input PySCF 2.15.1 CDIIS; no SCF or native program.

Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
PySCF scf/diis.py:40-127, lib/diis.py:141-279, scf/hf.py:805-830,
Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0).
The solve is unmodified. sys.setprofile observes its RETURN-frame locals.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pyscf
from pyscf import lib
from pyscf.scf import diis, hf

ROOT = Path(__file__).resolve().parent
HASHES = {'scf/diis.py': '634e25c42f8d3a22c36cccbe4e4ae717256d95db8d4cd4696f121adfddca00ff',
          'lib/diis.py': 'ccb9fdd8219047cb2dda449cd4c3e3ed2a2a1821e58602619bc821bf181d5a3c',
          'scf/hf.py': '2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738',
          'scf/uhf.py': 'c915f61e849ec9fa6b44e8e12ec9d22782b1ec6370eb6903477836fd3a238ce9'}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_source(threads):
    if pyscf.__version__ != '2.15.1':
        raise ValueError('requires PySCF 2.15.1')
    root = Path(pyscf.__file__).parent
    for p, h in HASHES.items():
        if digest(root/p) != h:
            raise ValueError('source changed: '+p)
    lib.num_threads(threads)

def arrays(row):
    s = np.asarray(row['s'], dtype=float)
    x = None if row['x'] is None else np.asarray(row['x'], dtype=float)
    return s, x

def iter_replay(row, diagnostics=True):
    """One complete sequence, with independent previous physical Focks."""
    s, x = arrays(row)
    def fresh():
        d = diis.CDIIS(Corth=x)
        d.incore = True
        d.space, d.rollback, d.damp = row['depth'], row['rollback'], row['damp']
        d.verbose = 0
        return d
    d = fresh()
    previous = None
    observed = {}
    def observe(frame, event, arg):
        if event == 'return' and frame.f_code is lib.diis.DIIS.extrapolate.__code__:
            loc = frame.f_locals
            observed.update(c=loc['c'].copy(), w=loc['w'].copy(), h=loc['h'].copy(),
                            projected=bool(np.any(abs(loc['w']) < 1e-14)))
    for i, step in enumerate(row['steps']):
        if step['event'] == 1:
            d = fresh()
        p, f = np.asarray(step['p']), np.asarray(step['f'])
        active = i >= row['start'] and step['event'] != 2
        if active:
            if diagnostics: sys.setprofile(observe)
            try:
                mixed = d.update(s, p, f, f_prev=previous)
            finally:
                if diagnostics: sys.setprofile(None)
        else:
            mixed = f.copy()
        dim = len(s) if x is None else x.shape[1]
        err = d.get_err_vec(d._head-1) if active else diis.get_err_vec(s, p, f, x)
        errors = np.asarray(err).reshape((row['channels'], dim, dim))
        # Canonical physical operators never push history or receive a shift.
        shifted = np.array(mixed, copy=True)
        if step['event'] != 2 and abs(row['shift'])*(1 if row['channels']==1 else 2) > 1e-4:
            if row['channels'] == 1:
                shifted = hf.level_shift(s, p*.5, mixed, row['shift'])
            else:
                shifted = np.array([hf.level_shift(s, p[k], mixed[k], row['shift']) for k in range(2)])
        packed = lambda a: np.asarray(a).reshape((row['channels'], len(s), len(s)))
        working = packed(shifted) if x is None else np.array([x.T@a@x for a in packed(shifted)])
        data = dict(errors=errors, mixed=packed(mixed), shifted=packed(shifted), working=working,
                    head=d._head, count=d.get_num_vec(), slots=list(d._bookkeep))
        if diagnostics:
            count = d.get_num_vec()
            data.update(gram=np.zeros((0,0)) if not count else d._H[1:count+1,1:count+1].copy(),
                        coefficients=np.zeros(0) if not count else observed['c'][1:].copy(),
                        eigenvalues=np.zeros(0) if not count else observed['w'].copy(),
                        projected=False if not count else observed['projected'])
        yield data
        previous = f.copy()

def replay(row, diagnostics=True):
    return list(iter_replay(row, diagnostics))

def read_inputs(path):
    """Read JSON freezes or retain only raw inputs of a checked-in pin panel.

    In the latter case the previous outputs are ignored by the oracle. This
    permits full molecular replay without storing a second copy of all inputs.
    """
    with path.open('rb') as f:
        if f.read(8) != b'ATVCDI01':
            return json.loads(path.read_text())['records']
        def uint():
            raw=f.read(4)
            if len(raw)!=4:raise ValueError('truncated CDIIS input')
            return struct.unpack('<I',raw)[0]
        def real():return struct.unpack('<d',f.read(8))[0]
        def text():return f.read(uint()).decode()
        def matrix():
            n,m=uint(),uint()
            raw=f.read(n*m*8)
            if len(raw)!=n*m*8:raise ValueError('truncated CDIIS matrix')
            return np.frombuffer(raw,dtype='<f8').reshape((n,m),order='F').copy()
        rows=[]
        for _ in range(uint()):
            row=dict(name=text(),group=text())
            for key in ('depth','rollback','start','channels'):row[key]=uint()
            row['damp'],row['shift']=real(),real()
            row['s']=matrix();x=matrix();row['x']=None if not x.size else x
            row['steps']=[]
            for _ in range(uint()):
                event=uint();arrays={}
                for key in ('p','f'):
                    a=np.array([matrix() for _ in range(row['channels'])])
                    arrays[key]=a[0] if row['channels']==1 else a
                row['steps'].append(dict(event=event,**arrays))
                for _ in range(row['channels']*4+3):matrix()
                for _ in range(3):uint()
                for _ in range(uint()):uint()
            rows.append(row)
        if f.read(1):raise ValueError('CDIIS trailing bytes')
        return rows

class Writer:
    def __init__(self, path, count):
        self.out = path.open('wb')
        self.out.write(b'ATVCDI01')
        self.uint(count)
    def uint(self, n): self.out.write(struct.pack('<I', n))
    def real(self, n): self.out.write(struct.pack('<d', n))
    def text(self, s):
        b = s.encode(); self.uint(len(b)); self.out.write(b)
    def matrix(self, a):
        a = np.asarray(a, dtype='<f8')
        if a.ndim == 1: a = a[:,None]
        self.uint(a.shape[0]); self.uint(a.shape[1])
        self.out.write(a.tobytes(order='F'))

def write_pins(path, rows):
    w = Writer(path, len(rows))
    decisions = []
    for row in rows:
        pins = replay(row)
        w.text(row['name']); w.text(row['group'])
        for key in ('depth','rollback','start','channels'): w.uint(row[key])
        w.real(row['damp']); w.real(row['shift'])
        s, x = arrays(row)
        w.matrix(s); w.matrix(np.zeros((0,0)) if x is None else x)
        w.uint(len(row['steps']))
        for step, pin in zip(row['steps'], pins):
            w.uint(step['event'])
            for key in ('p','f'):
                a = np.asarray(step[key]).reshape((row['channels'],len(s),len(s)))
                for b in a: w.matrix(b)
            for key in ('errors','mixed','shifted','working'):
                for b in pin[key]: w.matrix(b)
            w.matrix(pin['gram']); w.matrix(pin['coefficients']); w.matrix(pin['eigenvalues'])
            for key in ('head','count','projected'): w.uint(int(pin[key]))
            w.uint(len(pin['slots']))
            for slot in pin['slots']: w.uint(slot)
        decisions.append(dict(name=row['name'], projected=[p['projected'] for p in pins]))
    w.out.close()
    return decisions

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen-input',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'pins/gaussian_cdiis.bin')
    p.add_argument('--threads',type=int,default=16)
    a=p.parse_args(); check_source(a.threads)
    decisions=write_pins(a.output,read_inputs(a.frozen_input))
    meta=dict(pyscf=pyscf.__version__,threads=lib.num_threads(),source_sha256=HASHES,
              frozen_input_sha256=digest(a.frozen_input),pin_sha256=digest(a.output),
              units='Hartree; density/overlap dimensionless',
              ordering='matrices column-major; errors A.T-A; physical slots 0..count-1; H border first, positive ones',
              coefficients='captured from the unmodified extrapolate RETURN-frame, no second solver',
              depth_one='PySCF space=1 rollback=0 raises KeyError on second update; repeated depth-one uses rollback=1',
              source_license='Apache-2.0; Copyright 2014-2020 The PySCF Developers',records=decisions)
    a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(dict(records=len(decisions),sha256=meta['pin_sha256'])))

if __name__=='__main__': main()
