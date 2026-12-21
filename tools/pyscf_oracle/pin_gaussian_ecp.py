#!/usr/bin/env python3
"""Offline scalar ECP energy/analytic derivative pins; no PySCF at test time."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.dispersion.dftd3 import DFTD3Dispersion

ORIGINAL = Path('/root/data/dft-loop/bin/dftd3-original')


def original_dispersion(symbols, coords):
    with tempfile.TemporaryDirectory() as directory:
        xyz = Path(directory) / 'molecule.xyz'
        rows = [str(len(symbols)), 'omegaB97M D3(BJ), ATM=false']
        rows += [s+' '+' '.join(format(x*lib.param.BOHR, '.17g') for x in r)
                 for s, r in zip(symbols, coords)]
        xyz.write_text('\n'.join(rows)+'\n')
        command = [str(ORIGINAL), str(xyz)] + (['--grad'] if len(symbols) > 1 else [])
        run = subprocess.run(command,
                             text=True, capture_output=True, check=True)
        result = json.loads(run.stdout)
        if len(symbols) == 1:
            result['gradient_status'] = 'original program prints no gradient for one atom; energy-only control'
        return result


def molecule(geom, spin, charge=0):
    return gto.M(atom=geom, unit='Bohr', basis='def2-tzvppd',
                 ecp={'I': gto.basis.load_ecp('def2-tzvppd', 'I')},
                 spin=spin, charge=charge, cart=False, verbose=0)


def solve(mol, matched=True, dm0=None):
    mf = (dft.UKS if mol.spin else dft.RKS)(mol)
    mf.xc, mf.nlc, mf.disp = 'wb97m-v', 0, None
    mf.grids.level = 3
    if matched:
        mf.grids.alignment = 1
        mf.small_rho_cutoff = 0
        mf.grids.build(sort_grids=False)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
    mf.kernel(dm0=dm0)
    assert mf.converged, (mol.atom, mf.e_tot, mf.cycles)
    return mf


def public_reference(mol, primitive_density):
    if mol.natm == 1:
        # Choose a Cartesian-axis p hole with the established PySCF symmetry
        # solver, then remove all symmetry constraints for the actual oracle.
        # An arbitrarily oriented degenerate hole can stall at the finite-grid
        # rotational residual, in either engine, even with Newton refinement.
        aligned = mol.copy()
        aligned.symmetry = 'D2h'
        aligned.build(False, False)
        primitive_density = solve(aligned).make_rdm1()
    return solve(mol, dm0=primitive_density)


def public_pin(name, mol, mf):
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    gradient = grad.kernel()
    disp = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
    original = original_dispersion([mol.atom_pure_symbol(a) for a in range(mol.natm)], mol.atom_coords())
    assert abs(original['energy_hartree']-float(disp['energy'])) <= 1e-8
    if mol.natm > 1:
        assert np.max(abs(np.array(original['gradient_hartree_per_bohr'])-disp['gradient'])) <= 1e-7
    return dict(name=name, atomic_numbers=[gto.charge(mol.atom_pure_symbol(a)) for a in range(mol.natm)],
                coords_bohr=mol.atom_coords().tolist(), spin=mol.spin, charge=mol.charge,
                nelec=list(mol.nelec), nao=mol.nao, energy=mf.e_tot,
                gradient=gradient.tolist(), converged=bool(mf.converged),
                initial_density=mf.make_rdm1().tolist(),
                initial_density_convention='RKS total; UKS alpha,beta; independent converged PySCF state',
                initial_density_preparation=('PySCF D2h preparation followed by unconstrained C1 SCF'
                                             if mol.natm == 1 else 'unconstrained PySCF SCF'),
                iterations=mf.cycles,
                d3bj=dict(parameters=dict(s6=1, s8=.3908, a1=.5660, a2=3.1280),
                          atm=False, energy=float(disp['energy']), gradient=disp['gradient'].tolist(),
                          original=original))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if pyscf.__version__ != '2.15.1':
        ap.error('PySCF 2.15.1 required for this oracle snapshot')
    lib.num_threads(1)
    source = Path(pyscf.__file__).parent
    files = ['lib/gto/nr_ecp.c', 'lib/gto/nr_ecp_deriv.c', 'lib/gto/nr_ecp.h',
             'grad/rhf.py', 'grad/uhf.py', 'gto/mole.py', 'dft/rks.py', 'dft/uks.py',
             'grad/rks.py', 'grad/uks.py', 'dft/gen_grid.py', 'dft/numint.py',
             'dispersion/dftd3.py']
    out = dict(pyscf=pyscf.__version__, libxc=dft.libxc.__version__,
               original_d3_sha256=hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
               source_sha256={f: hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
               units='Hartree, Bohr, Hartree/Bohr',
               derivative_sign='ip=<nabla bra|U|ket>; dU=-owned ipnuc+center iprinv, plus transpose',
               settings=dict(basis='def2-tzvppd', ecp='def2-ecp', xc='wb97m-v', nlc=0,
                             dispersion=None, grid_level=3, grid_alignment=1, sort_grids=False,
                             small_rho_cutoff=0, cart=False, grid_response=True,
                             initial_guess='checked-in PySCF density, identical in both timing engines', max_cycle=200,
                             conv_tol=1e-12, conv_tol_grad=1e-8), cases=[], public_cases=[])
    out['primitive_settings'] = dict(basis='def2-tzvppd', ecp='def2-ecp', xc='wb97m-v',
                                    nlc=0, dispersion=None, grid_level=3,
                                    conv_tol=1e-12, conv_tol_grad=1e-8,
                                    max_cycle=200, initial_guess='minao',
                                    grid_alignment=8, sort_grids=True, small_rho_cutoff=1e-7)
    atoms = [('C', (.12,-.31,.09)), ('H',(1.84,.38,-.84)),
             ('H',(-.83,1.23,1.01)), ('H',(-.15,-1.92,-1.15)), ('I',(-1.29,-1.24,3.72))]
    for name, geom, spin in [('methyl_iodide', atoms, 0), ('iodine_open_shell', [('I',(.23,-.47,.61))], 1)]:
        mol = molecule(geom, spin)
        # Preserve the retained primitive density controls exactly. The atomic
        # p-hole is nearly degenerate; public_reference prepares an axis-aligned
        # seed for it. BOTH timing engines replay the final independent density.
        mf = solve(mol, matched=False)
        public_mf = public_reference(mol, mf.make_rdm1())
        out['public_cases'].append(public_pin(name, mol, public_mf))
        dmspin = mf.make_rdm1()
        dm = dmspin.sum(axis=0) if spin else dmspin
        nc, ns = mol.nao_cart(), mol.nao_nr()
        scale = cartesian_scale(mol)
        # Engine Cartesian AO = D * PySCF Cartesian AO; dual density D^-1 P D^-1.
        c2s = mol.cart2sph_coeff()
        dmc = (c2s @ dm @ c2s.T) / scale[:,None] / scale[None,:]
        center = next(iter(set(mol._ecpbas[:,gto.ATOM_OF].tolist())))
        data = dict(name=name, spin=spin, charge=0, atomic_numbers=[gto.charge(s) for s,_ in geom],
                    coords_bohr=mol.atom_coords().tolist(), nelec=list(mol.nelec),
                    basis_parameters=mol._basis, ecp_parameters=mol._ecp,
                    scf_energy=mf.e_tot, scf_density_spin=dmspin.tolist(), center=center,
                    density_cart=dmc.tolist(), density_sph=dm.tolist(), representations={})
        for cart, label in [(True,'cart'), (False,'sph')]:
            m = mol.copy(); m.cart = cart
            n = nc if cart else ns
            D = scale if cart else np.ones(n)
            rep = {}
            for channel in ['total','local','nonlocal']:
                q = m.copy()
                if channel != 'total':
                    mask = q._ecpbas[:,gto.ANG_OF] == -1
                    q._ecpbas = q._ecpbas[mask if channel == 'local' else ~mask].copy()
                mat = q.intor('ECPscalar') * D[:,None]*D[None,:]
                ip = q.intor('ECPscalar_ipnuc', comp=3) * D[None,:,None]*D[None,None,:]
                with q.with_rinv_at_nucleus(center):
                    ipc = q.intor('ECPscalar_iprinv', comp=3) * D[None,:,None]*D[None,None,:]
                du = np.zeros((m.natm,3,n,n))
                for a, (_,_,lo,hi) in enumerate(m.aoslice_by_atom()):
                    bra = np.zeros_like(ip)
                    bra[:,lo:hi,:] -= ip[:,lo:hi,:]
                    if a == center: bra += ipc
                    du[a] = bra + bra.transpose(0,2,1)
                density = dmc if cart else dm
                contracted = np.einsum('axij,ij->ax',du,density)
                rep[channel] = dict(matrix=mat.tolist(), ipnuc=ip.tolist(), iprinv=ipc.tolist(),
                                    nuclear_derivative=du.tolist(), contraction=contracted.tolist())
            data['representations'][label] = rep
        out['cases'].append(data)
        print(name, nc, ns, mf.e_tot, flush=True)
    # A molecular UKS control has nonzero forces, unlike atomic iodine.
    # The second conformer independently qualifies same-method geometry reuse.
    for name, shift in [('methyl_iodide_cation', 0), ('methyl_iodide_cation_changed', .08)]:
        geom = [(s, tuple(r)) for s, r in atoms]
        geom[-1] = ('I', (atoms[-1][1][0]+shift, atoms[-1][1][1], atoms[-1][1][2]))
        mol = molecule(geom, 1, 1)
        mf = solve(mol)
        out['public_cases'].append(public_pin(name, mol, mf))
        print(name, mol.nao, mf.e_tot, flush=True)
    args.output.write_text(json.dumps(out, separators=(',',':'))+'\n')
    write_header(out, args.output.with_suffix('.h'))

def cartesian_scale(mol):
    """Raw primitive-normalized engine AOs / contracted-normalized PySCF AOs.

    PySCF gto/mole.py make_bas_env/_nomalize_contracted_ao builds _env
    coefficients; retain the raw basis rows on the native side. The ratio
    is constant across primitives in one shell, including s/p common factors.
    """
    loc = mol.ao_loc_nr(cart=True)
    scale = np.ones(mol.nao_cart())
    occurrence = [0] * mol.natm
    for sh in range(mol.nbas):
        atom, l = mol.bas_atom(sh), mol.bas_angular(sh)
        row = mol._basis[mol.atom_pure_symbol(atom)][occurrence[atom]]
        occurrence[atom] += 1
        raw = np.asarray(row[1:])
        alpha = mol.bas_exp(sh)
        assert np.array_equal(alpha,raw[:,0]) and mol.bas_nctr(sh) == 1
        coeff = mol._env[mol._bas[sh,gto.PTR_COEFF]:][:len(alpha)]
        common = [1/np.sqrt(4*np.pi), np.sqrt(3/(4*np.pi))][l] if l < 2 else 1
        phys = (2*alpha/np.pi)**.75 * (4*alpha)**(l/2)
        nz = abs(coeff) > 0
        ratios = raw[nz,1]*phys[nz]/(coeff[nz]*common)
        assert np.max(abs(ratios-ratios[0])) < 1e-12
        scale[loc[sh]:loc[sh+1]] = ratios[0]
    return scale


def write_header(out, path):
    """Compact, dependency-free unit fixture, selected from the full JSON pins."""
    lines = ['// Generated by pin_gaussian_ecp.py; provenance in adjacent JSON.',
             '#pragma once', 'namespace gaussian_ecp_pins {',
             'struct Entry { int part, d, i, j; double value; };',
             'struct Case { int natm, ncart, nsph, center; const int* z; const double* xyz;',
             'const double* density_cart; const double* density_sph; const Entry* cart; int n_cart_entries;',
             'const Entry* sph; int n_sph_entries; const double* gradient; };']
    cases = []
    for data in out['cases']:
        name = data['name']
        natm = len(data['atomic_numbers'])
        nc, ns = len(data['density_cart']), len(data['density_sph'])
        for label in ['cart','sph']:
            n = nc if label == 'cart' else ns
            entries = []
            for part, ch in enumerate(['total','local','nonlocal']):
                r = data['representations'][label][ch]
                mat, ip, du = (np.asarray(r[k]) for k in ['matrix','ipnuc','nuclear_derivative'])
                for i in range(n):
                    for j in range(i+1): entries.append((part,-1,i,j,float(mat[i,j])))
                for d in range(3):
                    pairs={(i,(i*37+11*d)%n) for i in range(n)}
                    pairs.update((int(k//n),int(k%n)) for k in np.argsort(abs(ip[d]).ravel())[-64:])
                    for i,j in sorted(pairs):
                        entries.append((part,d,i,j,float(ip[d,i,j])))
                        for a in range(natm):
                            entries.append((part,3+3*a+d,i,j,float(du[a,d,i,j])))
            lines.append(f'inline constexpr Entry {name}_{label}[] = {{')
            lines += ['{%d,%d,%d,%d,%.17g},'%v for v in entries]
            lines.append('};')
        grad = [data['representations']['sph'][ch]['contraction'] for ch in ['total','local','nonlocal']]
        for key, arr, typ in [('z',data['atomic_numbers'],'int'), ('xyz',data['coords_bohr'],'double'),
                              ('density_cart',data['density_cart'],'double'),('density_sph',data['density_sph'],'double'),('gradient',grad,'double')]:
            lines.append(f'inline constexpr {typ} {name}_{key}[] = {{'+','.join(map(repr,np.asarray(arr).ravel().tolist()))+'};')
        cases.append('{%d,%d,%d,%d,%s_z,%s_xyz,%s_density_cart,%s_density_sph,%s_cart,sizeof(%s_cart)/sizeof(Entry),%s_sph,sizeof(%s_sph)/sizeof(Entry),%s_gradient}' % (natm,nc,ns,data['center'],*([name]*9)))
    lines += ['inline constexpr Case cases[] = {'+','.join(cases)+'};', '}']
    path.write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
