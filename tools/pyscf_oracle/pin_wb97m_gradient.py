#!/usr/bin/env python3
"""Offline PySCF analytic MGGA gradients; tests consume only checked-in pins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.grad import rks, uks
from pyscf.dispersion.dftd3 import DFTD3Dispersion


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--systems', default='water,water-cation')
    p.add_argument('--basis', default='def2-tzvppd')
    p.add_argument('--xc', default='wb97m-v')
    p.add_argument('--nlc', type=int, default=0)
    p.add_argument('--grid-level', type=int, default=3)
    p.add_argument('--grid-response', action='store_true', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert (a.basis, a.xc, a.nlc, a.grid_level) == ('def2-tzvppd', 'wb97m-v', 0, 3)
    lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    root = Path(__file__).resolve().parent
    energy = json.loads((root/'pins/wb97m_energy.json').read_text())
    source = Path(pyscf.__file__).parent
    files = ('grad/rks.py', 'grad/uks.py', 'grad/rhf.py', 'grad/uhf.py',
             'grad/dispersion.py', 'scf/dispersion.py', 'dft/numint.py', 'dft/libxc.py')
    pin = dict(pyscf=pyscf.__version__, libxc=dft.libxc.__version__,
               source_sha256={f: hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
               settings=dict(basis=a.basis, xc=a.xc, nlc=0, grid_level=3,
                             grid_response=True, translation_projection=False, cart=False, small_rho_cutoff=0,
                             grid_alignment=1, sort_grids=False,
                             initial_density="wb97m_energy.json converged spin density",
                             conv_tol=1e-12, conv_tol_grad=1e-8,
                             dispersion='separate wb97m D3BJ, ATM=false'),
               units='Hartree, Bohr, Hartree/Bohr; force = negative gradient', cases=[])
    for name in a.systems.split(','):
        base = next(c for c in energy['cases'] if c['name'] == name)
        charge = base['charge']
        coords = np.array(base['coords_bohr'])
        atoms = list(zip(base['atomic_numbers'], coords.tolist()))
        mol = gto.M(atom=atoms, unit='Bohr', basis=a.basis, charge=charge, spin=charge, cart=False, verbose=0)
        def solve(m, dm=None):
            mf = (dft.UKS if charge else dft.RKS)(m)
            mf.xc, mf.nlc, mf.disp = a.xc, 0, None
            mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 150
            mf.small_rho_cutoff = 0
            mf.grids.level, mf.grids.alignment = 3, 1
            mf.grids.build(sort_grids=False)
            mf.kernel(dm0=dm)
            assert mf.converged
            return mf
        dm0 = np.array(base['density'])
        if not charge:
            dm0 = dm0.sum(axis=0)
        mf = solve(mol, dm0)
        dm = mf.make_rdm1()
        grad = mf.nuc_grad_method()
        grad.grid_response = True
        total = grad.kernel()
        # Same full-response primitive as the transplanted native path, separate
        # from Coulomb/exchange/core/Pulay/nuclear derivatives.
        grid, v = (uks if charge else rks).get_vxc_full_response(mf._numint, mol, mf.grids, mf.xc, dm)
        xcgrad = np.array(grid, copy=True)
        for atom, (_, _, lo, hi) in enumerate(mol.aoslice_by_atom()):
            if charge:
                xcgrad[atom] += 2*np.einsum('sxij,sij->x', v[:,:,lo:hi], dm[:,lo:hi])
            else:
                xcgrad[atom] += 2*np.einsum('xij,ij->x', v[:,lo:hi], dm[lo:hi])
        # Transplanted grad/rhf.py and grad/uhf.py grad_elec contractions.
        # Bra derivatives carry the ket factor two; RKS exchange carries 1/2.
        dm_total = dm.sum(axis=0) if charge else dm
        dme = grad.make_rdm1e(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
        if charge:
            dme = dme.sum(axis=0)
        hcore = grad.hcore_generator(mol)
        overlap = grad.get_ovlp(mol)
        vj, vk = grad.get_jk(mol, dm)
        klr = grad.get_k(mol, dm, omega=0.3)
        if charge:
            vj = vj.sum(axis=0)
        core_grad, pulay, coulomb, full_exchange, erf_exchange = [np.zeros_like(total) for _ in range(5)]
        for atom, (_, _, lo, hi) in enumerate(mol.aoslice_by_atom()):
            core_grad[atom] = np.einsum('xij,ij->x', hcore(atom), dm_total)
            pulay[atom] = -2*np.einsum('xij,ij->x', overlap[:,lo:hi], dme[lo:hi])
            coulomb[atom] = 2*np.einsum('xij,ij->x', vj[:,lo:hi], dm_total[lo:hi])
            if charge:
                full_exchange[atom] = -2*.15*np.einsum('sxij,sij->x', vk[:,:,lo:hi], dm[:,lo:hi])
                erf_exchange[atom] = -2*.85*np.einsum('sxij,sij->x', klr[:,:,lo:hi], dm[:,lo:hi])
            else:
                full_exchange[atom] = -.15*np.einsum('xij,ij->x', vk[:,lo:hi], dm[lo:hi])
                erf_exchange[atom] = -.85*np.einsum('xij,ij->x', klr[:,lo:hi], dm[lo:hi])
        assert np.max(abs(total-(core_grad+pulay+coulomb+full_exchange+erf_exchange+xcgrad+grad.grad_nuc()))) < 1e-10
        disp = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
        differences = []
        for h in (0.001, 0.0005):
            fd = np.zeros_like(total)
            for atom in range(mol.natm):
                for axis in range(3):
                    values=[]
                    for sign in (1, -1):
                        displaced=coords.copy()
                        displaced[atom,axis] += sign*h
                        m=mol.copy().set_geom_(displaced, unit='Bohr')
                        values.append(solve(m, dm).e_tot)
                    fd[atom,axis] = (values[0]-values[1])/(2*h)
            differences.append(dict(step_bohr=h, gradient=fd.tolist(), max_error=float(np.max(abs(fd-total)))))
            print(name, h, differences[-1]['max_error'], flush=True)
        pin['cases'].append(dict(name=name, charge=charge, spin=charge, nao=mol.nao,
             atomic_numbers=base['atomic_numbers'], coords_bohr=coords.tolist(),
             density=(dm if charge else np.array([dm/2,dm/2])).tolist(),
             converged=bool(mf.converged), basis_sha256=base['basis_sha256'],
             energy=mf.e_tot, gradient=total.tolist(), force=(-total).tolist(),
             decomposition=dict(xc_full_response=xcgrad.tolist(), nuclear=grad.grad_nuc().tolist(),
                                core=core_grad.tolist(), pulay=pulay.tolist(), coulomb=coulomb.tolist(),
                                full_exchange=full_exchange.tolist(), erf_exchange=erf_exchange.tolist()),
             d3bj=dict(xc='wb97m', parameters=dict(s6=1, s8=0.3908, a1=0.5660, a2=3.1280), energy=float(disp['energy']), gradient=disp['gradient'].tolist(), atm=False),
             central_differences=differences))
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(pin, indent=2)+'\n')
    h=['// Generated offline by pin_wb97m_gradient.py; adjacent JSON records provenance.', '#pragma once', 'namespace wb97m_gradient {']
    for c in pin['cases']:
        prefix='uks' if c['spin'] else 'rks'
        for key in ('coords_bohr', 'density', 'gradient'):
            h.append('inline constexpr double '+prefix+'_'+key+'[] = {'+','.join(map(repr,np.array(c[key]).ravel().tolist()))+'};')
        h.append('inline constexpr double '+prefix+'_xc[] = {'+','.join(map(repr,np.array(c['decomposition']['xc_full_response']).ravel().tolist()))+'};')
    h.append('}')
    header = a.output.with_suffix('.h')
    content = '\n'.join(h)+'\n'
    if not header.exists() or header.read_text() != content:
        header.write_text(content)


if __name__ == '__main__':
    main()
