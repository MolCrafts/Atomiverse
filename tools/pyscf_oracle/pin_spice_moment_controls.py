#!/usr/bin/env python3
"""Offline translated, independently converged UKS controls; never run by tests.

PySCF 2.15.1 scf/hf.py moment contracts; dft/uks.py spin density;
grad/uks.py moving-grid response; dispersion/dftd3.py two-body D3BJ.
These controls qualify oracle conventions, not ATV or SPICE numerical bounds.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pin_spice_reference_subset import raw_quadrupole


def solve(symbols, xyz, charge, spin):
    import pyscf
    from pyscf import dft, gto
    from pyscf.dft import gen_grid, radi
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    mol = gto.M(atom=list(zip(symbols, xyz)), unit='Bohr', basis='def2-tzvppd',
                cart=False, charge=charge, spin=spin, verbose=0)
    mf = dft.UKS(mol, xc='wb97m-v')
    mf.nlc = False
    mf.disp = None
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 200
    mf.small_rho_cutoff = 0
    mf.grids.level = 3
    mf.grids.radi_method = radi.treutler_ahlrichs
    mf.grids.prune = gen_grid.nwchem_prune
    mf.grids.radii_adjust = radi.treutler_atomic_radii_adjust
    mf.grids.atomic_radii = radi.BRAGG_RADII
    mf.grids.becke_scheme = gen_grid.original_becke
    mf.grids.alignment = 1
    energy = mf.kernel()
    ordinary_converged = bool(mf.converged)
    if not ordinary_converged:
        # Existing PySCF SOSCF algorithm, not a changed convergence gate.
        mf = mf.newton()
        energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError('UKS control did not converge, including Newton refinement')
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    gradient = grad.kernel()
    dispersion = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
    density = mf.make_rdm1()
    with mol.with_common_orig((0., 0., 0.)):
        rr = mol.intor_symmetric('int1e_rr', comp=9)
    raw = raw_quadrupole(mol.atom_charges(), mol.atom_coords(), rr, density)
    dipole = mf.dip_moment(dm=density, unit='AU', origin=(0., 0., 0.), verbose=0)
    # Independent PySCF traceless implementation must match spin-summed raw Q.
    traceless = mf.quad_moment(dm=density, unit='AU', origin=(0., 0., 0.), verbose=0)
    np.testing.assert_allclose(traceless, (3 * raw - np.eye(3) * raw.trace()) / 2,
                               rtol=0, atol=1e-10)
    return {'pyscf_version': pyscf.__version__, 'converged': bool(mf.converged),
            'ordinary_scf_converged': ordinary_converged,
            'cycles': mf.cycles, 'nalpha_nbeta': list(mol.nelec),
            'total_energy': float(energy + np.asarray(dispersion['energy']).item()),
            'gradient': (gradient + dispersion['gradient']).tolist(),
            'dipole': dipole.tolist(), 'quadrupole_raw': raw.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.stem == "spice_multipoles":
        multipole_pins(args.output)
        return
    shift = np.array([.37, -.61, .23])
    symbols = ['O', 'H', 'H']
    xyz = np.array([[.1, -.2, .3], [1.5, .7, .2], [-.7, 1.2, -.4]])
    controls = [('water-neutral', 0, 0), ('water-cation', 1, 1)]
    result = {'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'settings': 'same explicit PySCF settings as spice_reference_subset; UKS, no ECP elements',
              'translation_bohr': shift.tolist(),
              'unqualified_attempts': [{'name': 'hydroxyl', 'symbols': ['O', 'H'],
                  'geometry_bohr': [[.2, -.3, .1], [1.7, .4, -.2]], 'charge': 0, 'spin': 1,
                  'status': 'failed', 'reason': 'ordinary SCF and Newton refinement both failed to converge in 200 cycles'}],
              'records': []}
    for name, charge, spin in controls:
        original = solve(symbols, xyz, charge, spin)
        translated = solve(symbols, xyz + shift, charge, spin)
        mu = np.asarray(original['dipole'])
        expected_mu = mu + charge * shift
        expected_q = (np.asarray(original['quadrupole_raw']) + np.outer(shift, mu)
                      + np.outer(mu, shift) + charge * np.outer(shift, shift))
        errors = {'energy': abs(translated['total_energy'] - original['total_energy']),
                  'gradient': float(np.max(np.abs(np.asarray(translated['gradient']) - original['gradient']))),
                  'dipole': float(np.max(np.abs(translated['dipole'] - expected_mu))),
                  'quadrupole_raw': float(np.max(np.abs(translated['quadrupole_raw'] - expected_q)))}
        limits = {'energy': 1e-6, 'gradient': 3e-6, 'dipole': 1e-5, 'quadrupole_raw': 1e-5}
        if any(errors[key] > limits[key] for key in errors):
            raise RuntimeError(f'{name}: translation failed: {errors}')
        result['records'].append({'name': name, 'symbols': symbols, 'geometry_bohr': xyz.tolist(),
                                  'charge': charge, 'spin': spin, 'original': original,
                                  'translated': translated, 'absolute_errors': errors, 'limits': limits})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def moment_model(mol):
    """Bounded level-3 control, deliberately separate from production replay."""
    from pyscf import dft
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='wb97m-v')
    mf.nlc, mf.disp = 0, None
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
    mf.small_rho_cutoff = 0
    mf.grids.level, mf.grids.alignment = 3, 1
    mf.grids.build(sort_grids=False)
    return mf


def moment_molecule(z, xyz, charge=0, spin=0):
    from pyscf import gto
    elements = set(map(int, z))
    ecp = {'I': gto.basis.load_ecp('def2-tzvppd', 'I')} if 53 in elements else {}
    return gto.M(atom=list(zip(map(int,z),xyz)), unit='Bohr', basis='def2-tzvppd',
                 ecp=ecp, charge=charge, spin=spin, cart=False, verbose=0)


def moment_values(mol, dm):
    from pyscf.scf import hf
    total = dm.sum(axis=0) if dm.ndim == 3 else dm
    with mol.with_common_orig((0.,0.,0.)):
        r = mol.intor_symmetric('int1e_r', comp=3)
        rr = mol.intor_symmetric('int1e_rr', comp=9)
    mu = hf.dip_moment(mol, total, unit='AU', origin=(0,0,0), verbose=0)
    raw = raw_quadrupole(mol.atom_charges(), mol.atom_coords(), rr, total)
    quad = hf.quad_moment(mol, total, unit='AU', origin=(0,0,0), verbose=0)
    np.testing.assert_allclose(quad, (3*raw-np.eye(3)*raw.trace())/2, atol=1e-10, rtol=0)
    return mu, raw


def multipole_pins(output):
    import os
    import pyscf
    from pyscf import gto, lib
    from pin_gaussian_ecp import cartesian_scale
    if pyscf.__version__ != '2.15.1':
        raise RuntimeError('PySCF 2.15.1 required')
    lib.num_threads(int(os.environ.get('OMP_NUM_THREADS','8')))
    root = Path(__file__).resolve().parent
    source = Path(pyscf.__file__).parent
    cint = Path('/root/data/dft-loop/oracle-src/libcint-v6.2.0')
    files = ['scf/hf.py','scf/uhf.py','gto/mole.py','dft/gen_grid.py','dft/numint.py','dft/libxc.py']
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out = dict(schema=1, pyscf=pyscf.__version__, libxc=pyscf.dft.libxc.__version__,
        generator_sha256=sha(Path(__file__)),
        source_sha256={f:sha(source/f) for f in files},
        libcint_source_sha256={f:sha(cint/f) for f in ['src/g1e.c','src/g1e.h','src/autocode/intor1.c','LICENSE']},
        library_sha256={f:sha(source/f) for f in ['lib/libcgto.so','lib/deps/lib/libcint.so']},
        settings=dict(basis='def2-tzvppd', ecp='explicit def2-ECP on I (28 core electrons)',
            xc='wb97m-v', nlc=0, dispersion=None, grid_level=3, grid_alignment=1,
            sort_grids=False, small_rho_cutoff=0, conv_tol=1e-12, conv_tol_grad=1e-8,
            max_cycle=200, origin_bohr=[0,0,0],
            qualification='bounded level-3 controls, not final production SPICE replay'),
        units='Bohr, Hartree, e*Bohr, e*Bohr^2',
        operators='S,x,y,z,xx,xy,xz,yy,yz,zz; selected complete shell-pair blocks; raw Q row-major',
        normalization='engine Cartesian AO = D * PySCF Cartesian AO; density dual D^-1 Pcart D^-1; spherical PySCF order',
        translation_bohr=[.37,-.61,.23], cases=[])
    xyz=np.array([[.1,-.2,.3],[1.5,.7,.2],[-.7,1.2,-.4]])
    shift=np.array(out['translation_bohr'])
    iodine=json.loads((root/'gaussian_ecp_pins.json').read_text())
    icase=next(c for c in iodine['public_cases'] if c['name']=='methyl_iodide')
    controls=[('water', [8,1,1], xyz, 0, 0),
              ('water_translated', [8,1,1], xyz+shift, 0, 0),
              ('water_cation', [8,1,1], xyz, 1, 1),
              ('water_cation_translated', [8,1,1], xyz+shift, 1, 1),
              ('methyl_iodide', icase['atomic_numbers'], np.array(icase['coords_bohr']), 0, 0)]
    for name,z,coords,charge,spin in controls:
        mol=moment_molecule(z, coords, charge, spin)
        mf=moment_model(mol)
        seed=np.array(icase['initial_density']) if name=='methyl_iodide' else None
        mf.kernel(dm0=seed)
        ordinary=bool(mf.converged)
        if not mf.converged:
            mf=mf.newton()
            mf.kernel()
        if not mf.converged:
            raise RuntimeError(name+' failed ordinary/Newton SCF')
        dm=np.asarray(mf.make_rdm1())
        total=dm.sum(axis=0) if spin else dm
        mu,raw=moment_values(mol,dm)
        scale=cartesian_scale(mol)
        c2s=mol.cart2sph_coeff()/scale[:,None]
        dmc=c2s@total@c2s.T
        # Every l pair in both orders, tight/diffuse and diagonal/intercenter.
        selected=set()
        for la in range(4):
            for lb in range(4):
                pairs=[(a,b) for a in range(mol.nbas) for b in range(mol.nbas)
                       if mol.bas_angular(a)==la and mol.bas_angular(b)==lb]
                if pairs:
                    selected.update((pairs[0],pairs[-1]))
                    inter=[p for p in pairs if mol.bas_atom(p[0])!=mol.bas_atom(p[1])]
                    if inter: selected.add(inter[len(inter)//2])
        blocks=[]
        # All nine rr are pinned in JSON; the kernel computes six independent
        # lanes and exposes the symmetric nine tensor on Frame.
        for a,b in sorted(selected):
            entry=dict(a=a,b=b,l_a=mol.bas_angular(a),l_b=mol.bas_angular(b))
            for cart,label in [(True,'cart'),(False,'sph')]:
                m=mol.copy();m.cart=cart
                loc=m.ao_loc_nr()
                vals=[m.intor_by_shell('int1e_ovlp',(a,b))[None,:,:],
                      m.intor_by_shell('int1e_r',(a,b),comp=3),
                      m.intor_by_shell('int1e_rr',(a,b),comp=9)]
                mat=np.concatenate(vals)
                if cart:
                    mat*=scale[loc[a]:loc[a+1]][None,:,None]*scale[loc[b]:loc[b+1]][None,None,:]
                entry[label]=mat.tolist()
            blocks.append(entry)
        c=dict(name=name, atomic_numbers=list(map(int,z)), effective_charges=mol.atom_charges().tolist(),
            coords_bohr=mol.atom_coords().tolist(), charge=charge, spin=spin, nelec=list(mol.nelec),
            converged=bool(mf.converged), ordinary_scf_converged=ordinary, cycles=mf.cycles,
            energy=mf.e_tot, nao=mol.nao, ncart=mol.nao_cart(), density_spin=dm.tolist(),
            density_sph=total.tolist(), density_cart=dmc.tolist(),
            basis_parameters=mol._basis, ecp_parameters=mol._ecp,
            ao_labels=mol.ao_labels(), cart_ao_labels=mol.cart_labels(),
            cart_scale=scale.tolist(), shell_angular=mol._bas[:,gto.ANG_OF].tolist(),
            dipole=mu.tolist(), quadrupole_raw=raw.tolist(), blocks=blocks)
        out['cases'].append(c)
        print('pinned',name,mol.nao,'cycles',mf.cycles,flush=True)
    for i,j in [(0,1),(2,3)]:
        a,b=out['cases'][i],out['cases'][j]
        mu=np.array(a['dipole']); raw=np.array(a['quadrupole_raw']);q=a['charge']
        de=np.max(abs(np.array(b['dipole'])-(mu+q*shift)))
        qe=np.max(abs(np.array(b['quadrupole_raw'])-(raw+np.outer(shift,mu)+np.outer(mu,shift)+q*np.outer(shift,shift))))
        if de>1e-5 or qe>1e-4: raise RuntimeError(('translation',de,qe))
        a['translation_errors']=dict(dipole=float(de),quadrupole_raw=float(qe))
    # Frozen-density term timing, not a new SCF convergence claim. Real checked-in
    # SPICE geometry, dense positive-semidefinite probe in the spherical basis.
    disp=json.loads((root/'pins/wb97m_d3bj.json').read_text())
    perf=next(r['input'] for r in disp['records'] if r['input']['name']=='spice_103147721_0')
    pmol=moment_molecule(perf['atomic_numbers'],perf['positions_bohr'],
                         spin=sum(perf['atomic_numbers']) % 2)
    i=np.arange(pmol.nao)
    probe=.02*np.cos(i[:,None]+.3)*np.cos(i[None,:]+.3)/(1+abs(i[:,None]-i[None,:]))
    mu,raw=moment_values(pmol,probe)
    out['performance_geometry']=dict(name=perf['name'],atomic_numbers=perf['atomic_numbers'],
        coords_bohr=perf['positions_bohr'],source='SPICE 2.0.1 group 103147721 conformer 0',
        density='Pij = .02*cos(i+.3)*cos(j+.3)/(1+abs(i-j)), zero-based spherical AO indices; frozen probe only',
        density_kind='frozen-probe', density_sph=probe.tolist(),
        charge=pmol.charge,spin=pmol.spin,nelec=list(pmol.nelec),
        effective_charges=pmol.atom_charges().tolist(),
        nao=pmol.nao,ncart=pmol.nao_cart(),basis_parameters=pmol._basis,ecp_parameters=pmol._ecp,
        density_electrons=float(np.einsum('ij,ji',pmol.intor_symmetric('int1e_ovlp'),probe)),
        dipole=mu.tolist(),quadrupole_raw=raw.tolist(),
        source_pin_sha256=sha(root/'pins/wb97m_d3bj.json'))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    write_moment_header(out,output.with_suffix('.h'))


def write_moment_header(out,path):
    lines=['// Offline PySCF 2.15.1; generated by pin_spice_moment_controls.py.',
           '// Adjacent JSON retains settings, complete selected blocks and provenance.',
           '#pragma once','namespace spice_multipoles {',
           'struct Block { int a,b,na,nb; const double* cart; const double* sph; };',
           'struct Case { const char* name; int natm,nao,ncart,charge,spin; const int* z; const double* xyz;',
           'const double* density; const double* mu; const double* q; const Block* blocks; int nblocks; };']
    def arr(name,values,typ='double'):
        vals=np.asarray(values).ravel().tolist()
        lines.append('inline constexpr '+typ+' '+name+'[] = {'+','.join(map(repr,vals))+'};')
    cases=[]
    for c in out['cases']:
        name=c['name']
        for key,values,typ in [('z',c['atomic_numbers'],'int'),('xyz',c['coords_bohr'],'double'),
            ('density',c['density_spin'],'double'),('mu',c['dipole'],'double'),('q',c['quadrupole_raw'],'double')]:
            arr(name+'_'+key,values,typ)
        entries=[]
        for k,b in enumerate(c['blocks']):
            prefix=name+'_block'+str(k)
            for rep in ['cart','sph']:
                # S, r, six independent rr. rr order in JSON: xx,xy,xz,yx,yy,yz,zx,zy,zz.
                arr(prefix+'_'+rep,np.array(b[rep])[[0,1,2,3,4,5,6,8,9,12]])
            entries.append('{%d,%d,%d,%d,%s_cart,%s_sph}'%(b['a'],b['b'],len(b['cart'][0]),len(b['cart'][0][0]),prefix,prefix))
        lines.append('inline constexpr Block '+name+'_blocks[] = {'+','.join(entries)+'};')
        cases.append('{"%s",%d,%d,%d,%d,%d,%s_z,%s_xyz,%s_density,%s_mu,%s_q,%s_blocks,%d}'%(name,len(c['atomic_numbers']),c['nao'],c['ncart'],c['charge'],c['spin'],*([name]*6),len(entries)))
    lines.append('inline constexpr Case cases[] = {'+','.join(cases)+'};')
    lines.append('}')
    path.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
