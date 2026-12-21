#!/usr/bin/env python3
"""Offline target-basis energy and unscaled spin exchange pins; never run by tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import pyscf
from pyscf import dft, gto, lib

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--systems', default='water,water-cation')
p.add_argument('--basis', default='def2-tzvppd')
p.add_argument('--xc', default='wb97m-v')
p.add_argument('--nlc', type=int, default=0)
p.add_argument('--grid-level', type=int, default=3)
p.add_argument('--output', type=Path, default=Path(__file__).parent/'pins/wb97m_energy.json')
a = p.parse_args()
assert (a.basis, a.xc, a.nlc, a.grid_level) == ('def2-tzvppd', 'wb97m-v', 0, 3)
lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
root = Path(__file__).resolve().parent
atoms = json.loads((root/'pins/gaussian_xc_density.json').read_text())['atoms']
source = Path(pyscf.__file__).parent
pin = dict(basis=a.basis, xc=a.xc, nlc=0, dispersion=None, cart=False,
           grid_level=3, small_rho_cutoff=0, init_guess='minao', damping=0,
           conv_tol=1e-11, conv_tol_grad=1e-7, max_cycle=100,
           pyscf=pyscf.__version__, libxc=dft.libxc.__version__, threads=lib.num_threads(),
           units='Hartree, Bohr; spin densities and unscaled full/erf K in spherical PySCF AO order',
           algorithm='PySCF rks/uks.get_veff and rks.energy_elec; omega=.3; .15 full K + .85 erf K; RKS F -K/2 and E -Tr(DK)/4; UKS independent F -K and E -sum Tr(Dspin Kspin)/2',
           timing_boundary='four independent complete fresh-method kernel calls including level-3 grid setup; process cumulative peak RSS',
           source_sha256={f: hashlib.sha256((source/f).read_bytes()).hexdigest()
                          for f in ('dft/rks.py','dft/uks.py','dft/numint.py','dft/libxc.py')}, cases=[])
for name in a.systems.split(','):
    assert name in ('water', 'water-cation')
    charge = int(name == 'water-cation')
    mol = gto.M(atom=atoms, unit='Bohr', basis=a.basis, cart=False, charge=charge, spin=charge, verbose=0)
    times=[]
    for trial in range(4):
        start=time.perf_counter()
        mf = (dft.UKS if charge else dft.RKS)(mol)
        mf.xc, mf.nlc, mf.disp = a.xc, 0, None
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = pin['conv_tol'], pin['conv_tol_grad'], pin['max_cycle']
        mf.small_rho_cutoff = 0
        mf.grids.level, mf.grids.alignment = 3, 1
        mf.grids.build(sort_grids=False)
        mf.kernel()
        assert mf.converged
        times.append(time.perf_counter()-start)
    dm=mf.make_rdm1()
    spin=dm if charge else np.array([dm/2,dm/2])
    k=mf.get_k(mol,spin)
    klr=mf.get_k(mol,spin,omega=.3)
    veff=mf.get_veff(mol,dm)
    ex=-.5*np.einsum('sij,sji',spin,.15*k+.85*klr)
    one=np.einsum('ij,ji',spin.sum(axis=0),mf.get_hcore())
    case=dict(name=name,charge=charge,spin=charge,nelec=list(mol.nelec),nao=mol.nao,
              atomic_numbers=mol.atom_charges().tolist(),coords_bohr=mol.atom_coords().tolist(),
              ao_order=mol.ao_labels(),density=spin.tolist(),full_k=k.tolist(),erf_k=klr.tolist(),
              converged=bool(mf.converged),iterations=mf.cycles,energy=mf.e_tot,
              decomposition=dict(one=float(one),coulomb=float(veff.ecoul),exact_exchange=float(ex),
                                 xc_grid=float(veff.exc-ex),nuclear=mol.energy_nuc()),
              cold_s=times[0],warm_s=times[1:],best_warm_s=min(times[1:]),
              process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              basis_sha256=hashlib.sha256(json.dumps(mol._basis,sort_keys=True).encode()).hexdigest())
    pin['cases'].append(case)
    grid=np.column_stack((mf.grids.coords,mf.grids.weights)).tolist()
    if 'grid' in pin:
        assert grid == pin['grid'], 'systems must share the exact quadrature'
    pin['grid']=grid
    print(name,case['energy'],times,flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(pin,indent=2)+'\n')
# Compact C++ header for private single-contraction units, no runtime JSON parser.
h=['// Generated offline by pin_wb97m_energy.py; see adjacent JSON provenance.','#pragma once','namespace wb97m_energy {']
for c in pin['cases']:
    prefix='rks' if c['spin']==0 else 'uks'
    for key in ('coords_bohr','density','full_k','erf_k'):
        h.append('inline constexpr double '+prefix+'_'+key+'[] = {'+','.join(map(repr,np.asarray(c[key]).ravel().tolist()))+'};')
h.append('}')
a.output.with_suffix('.h').write_text('\n'.join(h)+'\n')
