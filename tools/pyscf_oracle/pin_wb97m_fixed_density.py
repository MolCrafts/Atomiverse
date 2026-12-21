#!/usr/bin/env python3
"""Offline omegaB97M EXC/VXC on the existing Gaussian density pins."""
import json
import hashlib
import inspect
import pyscf
from pathlib import Path
import numpy as np
from pyscf.dft import libxc, numint
root = Path(__file__).resolve().parent
assert pyscf.__version__ == '2.15.1' and libxc.__version__ == '7.1.2'
source = json.loads((root/'pins/gaussian_xc_density.json').read_text())
lines=['// Offline PySCF 2.15.1/libxc 7.1.2; pin_wb97m_fixed_density.py',
       '#pragma once', 'namespace wb97m_fixed {']
lines += ['// Input SHA256: '+hashlib.sha256((root/'pins/gaussian_xc_density.json').read_bytes()).hexdigest(),
          '// PySCF numint.py SHA256: '+hashlib.sha256(Path(inspect.getfile(numint)).read_bytes()).hexdigest()]
weights=np.array([.2,-.3,.6,.8,1.,1.2])
entries=[]
for c in source['cases']:
    if c['kind'] != 'physical': continue
    ao=np.array(c['ao']); rho=np.array(c['raw_mgga'])
    restricted=c['name']=='H2O'
    exc,vxc,*_=libxc.eval_xc('wb97m-v',rho.sum(axis=0) if restricted else rho,spin=0 if restricted else 1,deriv=1)
    energy=float(np.dot(weights*(rho[:,0].sum(axis=0)),exc))
    wvs=[numint._rks_mgga_wv0(rho.sum(axis=0),vxc,weights)]*2 if restricted else numint._uks_mgga_wv0(rho,vxc,weights)
    mats=[]
    for wv in wvs:
        aow=np.einsum('xgi,xg->gi',ao[:4],wv[:4])
        v=ao[0].T@aow
        for d in range(1,4): v+=ao[d].T@(ao[d]*wv[5,:,None])
        mats.append(v+v.T)
    i=len(entries)
    lines.append(f'inline constexpr double v{i}[] = {{'+','.join(repr(float(x)) for x in np.array(mats).ravel())+'};')
    entries.append(f'{{{str(restricted).lower()}, {energy!r}, v{i}}}')
lines+=['struct Case {bool restricted; double energy; const double* v;};', 'inline constexpr Case cases[] = {'+','.join(entries)+'};','}']
(root/'pins/wb97m_fixed_density.h').write_text('\n'.join(lines)+'\n')
