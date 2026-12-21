#!/usr/bin/env python3
"""Offline fixed 14-solve production replay; never registered with CTest.

Calls PySCF 2.15.1 (Apache-2.0): dft/rks.py, grad/rks.py, df/incore.py,
df/grad/rhf.py and df/grad/rks.py including grid/auxiliary response.
Libxc 7.1.2 functional 531 (MPL-2.0), NLC disabled. Historical radial/radii
transplants: spice_historical_controls.py (Psi4 v1.4.1/v1.8.1, LGPL-3.0).
Dispersion: pyscf-dispersion dftd3.py (GPL-3.0+), simple-dftd3; independently
checked with original Grimme dftd3@8e5463e (GPL-1+). No native outputs used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from pin_spice_reference_subset import MD5, extract
from spice_historical_controls import (BS_RADII, TREUTLER_ETA, LibxcControl,
    audit_df, content_hash, dual_dispersion, filter_grid, historical_radial,
    response_gradient, scf_observables, sha256)
from spice_production import (LIMITS, MOMENTS, UNITS, atomic_json, validate_manifest,
                               validate_replay)

ROOT = Path(__file__).parent
ORIGINAL = Path('/root/data/dft-loop/bin/dftd3-original')


def source_fingerprint(executable):
    import pyscf
    import scipy
    from pyscf import dft
    site = Path(pyscf.__file__).parent
    python_sources = ['dft/rks.py', 'dft/radi.py', 'dft/gen_grid.py', 'dft/LebedevGrid.py',
        'dft/numint.py', 'dft/libxc.py', 'grad/rks.py', 'grad/rhf.py', 'df/df.py',
        'df/df_jk.py', 'df/incore.py', 'df/addons.py', 'df/grad/rhf.py', 'df/grad/rks.py',
        'scf/hf.py', 'scf/diis.py', 'gto/eval_gto.py', 'gto/mole.py',
        'dispersion/dftd3.py', 'lib/dft/libxc_itrf.c', 'lib/deps/include/xc.h',
        'lib/deps/include/xc_funcs.h']
    local = ['pin_spice_production_replay.py', 'spice_production.py',
        'spice_historical_controls.py', 'pin_spice_reference_subset.py',
        'qualify_spice_reference_subset.py']
    return dict(pyscf_version=pyscf.__version__, libxc_version=dft.libxc.__version__,
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        pyscf_source_sha256={p: sha256(site/p) for p in python_sources},
        pyscf_library_sha256={str(p.relative_to(site)): sha256(p)
                              for p in sorted((site/'lib').rglob('*.so'))},
        harness_sha256={p: sha256(ROOT/p) for p in local},
        original_d3_wrapper_sha256=sha256(executable),
        original_d3_binary_sha256=sha256('/root/data/dft-loop/oracle-src/dftd3-original/dftd3'))


def molecule(source, manifest):
    from pyscf import gto
    symbols = [gto.mole._symbol(z) for z in source['atomic_numbers']]
    basis = {s: manifest['basis']['orbital'][s] for s in set(symbols)}
    ecp = {s: manifest['basis']['ecp'][s] for s in set(symbols) if s in manifest['basis']['ecp']}
    return gto.M(atom=list(zip(symbols, source['spice']['conformations']['value'])),
        unit='Bohr', cart=False, symmetry=False, charge=source['charge'], spin=source['spin'],
        basis=basis, ecp=ecp, verbose=0, max_memory=manifest['settings']['max_memory_mb'])


def solver_identity(mol):
    return dict(nao=mol.nao, nelectron=mol.nelectron,
        orbital_basis_sha256=content_hash(mol._basis), ecp_sha256=content_hash(mol._ecp))


def freeze_manifest(executable):
    """Freeze setup/data only, taking observed metric ranks from retained evidence."""
    from pyscf import gto
    from pyscf.dft import gen_grid
    from qualify_spice_reference_subset import qualify
    pins_path = ROOT/'pins/spice_reference_subset.json'
    pins = json.loads(pins_path.read_text())
    provenance = json.loads((ROOT/'pins/spice_reference_provenance.json').read_text())
    history_path = ROOT/'pins/spice_reference_settings.json'
    history = json.loads(history_path.read_text())
    historical = qualify(pins, pins, provenance)
    elements = sorted({gto.mole._symbol(z) for row in pins['records'] for z in row['atomic_numbers']})
    settings = dict(xc='wb97m-v', libxc_functional=531, nlc=False,
        dispersion=dict(xc='wb97m', version='d3bj', atm=False,
                        s6=1., s8=.3908, a1=.5660, a2=3.1280, additions=1),
        orbital_basis='spherical def2-TZVPPD', auxiliary_basis='def2-universal-JKFIT for J and K',
        scf=dict(conv_tol=1e-11, conv_tol_grad=1e-7, direct_scf_tol=1e-12, max_cycle=200,
                 init_guess='minao', diis=True, diis_space=8, diis_start_cycle=1,
                 diis_space_rollback=0, diis_damp=0, damp=0, level_shift=0,
                 direct_scf=True, conv_check=True),
        grid=dict(atom_grid=[75, 302], prune=None, radial='historical Treutler alpha=1',
                  partition='Becke, three iterations; historical sqrt radii Treutler adjustment',
                  alignment=1, sort_grids=True, weight_mask='abs(w)>1e-15',
                  weight_cutoff=1e-15, small_rho_cutoff=0.,
                  ao_cutoff=1e-15, product_cutoff=1e-13, occupation_drop=1e-12,
                  blocksize=56, nbins=100, xc_density_threshold=1e-13),
        metrics=dict(requested='CD', fallback='eig', absolute_eigenvalue_cutoff=1e-7,
                     gradient_policy='same requested CD/eigen fallback and absolute cutoff'),
        response=dict(grid=True, auxiliary=True, weight_derivative_mask='same abs(w)>1e-15'),
        max_memory_mb=4000, df_blockdim=240,
        execution=dict(omp_threads=8, openblas_threads=1, fresh_molecule_and_guess_each_record=True))
    manifest = dict(schema_version=1, kind='spice_production_manifest', source_md5=MD5,
        retained_pins_sha256=sha256(pins_path), historical_study_sha256=sha256(history_path),
        sources=source_fingerprint(executable), settings=settings, units=UNITS, moments=MOMENTS,
        native_limits=LIMITS,
        basis=dict(orbital={s:gto.basis.load('def2-tzvppd', s) for s in elements},
                   auxiliary={s:gto.basis.load('def2-universal-jkfit', s) for s in elements},
                   ecp={s:gto.basis.load_ecp('def2-tzvppd', s) for s in elements if gto.charge(s)>36}),
        grid_data=dict(bs_radii_bohr=BS_RADII.tolist(), treutler_eta=TREUTLER_ETA.tolist(),
                       angular_xyzw=gen_grid.MakeAngularGrid(302).tolist(),
                       angular_order='PySCF MakeAngularGrid(302), frozen rows; radial then angular'),
        historical_psi4_settings=[r['recovered_settings'] for r in historical['records']], records=[])
    for pin, old in zip(pins['records'], history['records']):
        source = {k:v for k,v in pin.items() if k != 'pyscf'}
        row = old['panels']['historical-controls']['geometries']['rounded']
        if row['geometry_sha256'] != content_hash(source['spice']['conformations']['value']):
            raise ValueError('Retained metric observations have changed geometry')
        identity = solver_identity(molecule(source, manifest))
        if any(row[k] != v for k,v in identity.items()):
            raise ValueError('Retained basis/ECP identity mismatch')
        manifest['records'].append(dict(source_group=source['source_group'],
            conformer_index=source['conformer_index'], source=source, source_sha256=content_hash(source),
            solver_identity=identity, grid=row['grid'], metrics={k:{field:value[field]
                for field in ('method', 'absolute_eigenvalue_cutoff', 'numerical_rank',
                              'actual_cderi_rows', 'dimension')} for k,value in row['metrics'].items()}))
    validate_manifest(manifest)
    return manifest


def solve(frozen, manifest, executable):
    from pyscf import dft, scf
    from pyscf.dft import radi, gen_grid, libxc
    source = frozen['source']
    mol = molecule(source, manifest)
    settings = manifest['settings']
    auxiliary = {s:manifest['basis']['auxiliary'][s] for s in set(mol.elements)}
    mf = dft.RKS(mol, xc=settings['xc']).density_fit(with_df=audit_df(
        mol, auxiliary, settings['metrics']['requested'],
        settings['metrics']['absolute_eigenvalue_cutoff']), only_dfj=False)
    mf.nlc, mf.disp = False, None
    mf.with_df.blockdim = settings['df_blockdim']
    mf.max_memory = settings['max_memory_mb']
    for key, value in settings['scf'].items():
        setattr(mf, key, value)
    mf.DIIS = scf.diis.CDIIS
    mf.chkfile = None
    mf.small_rho_cutoff = settings['grid']['small_rho_cutoff']
    mf.grids.atom_grid = tuple(settings['grid']['atom_grid'])
    mf.grids.prune = None
    mf.grids.radi_method = historical_radial
    mf.grids.atomic_radii = np.asarray(manifest['grid_data']['bs_radii_bohr'])
    mf.grids.radii_adjust = radi.treutler_atomic_radii_adjust
    mf.grids.becke_scheme, mf.grids.alignment = gen_grid.original_becke, 1
    mf.grids.cutoff = settings['grid']['ao_cutoff']
    mf._numint.cutoff = settings['grid']['product_cutoff']
    library = LibxcControl(Path(dft.__file__).parent.parent/'lib/deps/lib/libxc.so',
                           '7.1.2', settings['grid']['xc_density_threshold'])
    try:
        libxc.define_xc_(mf._numint, library, xctype='MGGA', hyb=sum(library.rsh[1:]), rsh=library.rsh)
        mf.grids.build(sort_grids=settings['grid']['sort_grids'])
        grid = filter_grid(mf.grids, settings['grid']['weight_cutoff'])
        energy = mf.kernel()
        if not mf.converged:
            raise RuntimeError('Production SCF did not converge in 200 cycles')
        gradient = response_gradient(mf, settings['grid']['weight_cutoff'],
            settings['metrics']['requested'], settings['metrics']['absolute_eigenvalue_cutoff'])
        dual = dual_dispersion(mol, executable)
        dispersion = dict(energy=dual['pyscf']['energy_hartree'],
                          gradient=np.asarray(dual['pyscf']['gradient_hartree_per_bohr']))
        return dict(source_group=frozen['source_group'], conformer_index=frozen['conformer_index'],
            source_sha256=frozen['source_sha256'],
            geometry_sha256=content_hash(source['spice']['conformations']['value']),
            solver_identity=solver_identity(mol), converged=bool(mf.converged), cycles=mf.cycles,
            grid=grid, metrics={'full': mf.with_df.metric_audit,
                                'erf_0.3': mf.with_df._rsh_df['0.300000'].metric_audit},
            **scf_observables(mf, energy, gradient, dispersion), scf_gradient=gradient.tolist(),
            independent_dispersion=dual)
    finally:
        library.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spice', type=Path)
    parser.add_argument('--manifest', type=Path, default=ROOT/'inputs/spice_production_replay.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--freeze-manifest', action='store_true', help='Freeze setup/data, without solving')
    parser.add_argument('--dftd3-original', type=Path, default=ORIGINAL)
    args = parser.parse_args()
    if args.freeze_manifest:
        atomic_json(args.manifest, freeze_manifest(args.dftd3_original))
        return
    if not args.spice or not args.output:
        parser.error('--spice and --output are required for production generation')
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    sources = source_fingerprint(args.dftd3_original)
    if sources != manifest['sources'] or (sources['pyscf_version'],sources['libxc_version']) != ('2.15.1','7.1.2'):
        raise ValueError('Changed oracle source/library identity; regenerate/review manifest explicitly')
    execution = manifest['settings']['execution']
    if (os.environ.get('OMP_NUM_THREADS') != str(execution['omp_threads']) or
            os.environ.get('OPENBLAS_NUM_THREADS') != str(execution['openblas_threads'])):
        raise ValueError('Use the frozen OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1')
    from pyscf import lib
    from pyscf.dft import gen_grid, numint
    if (lib.num_threads() != 8 or gen_grid.BLKSIZE != 56 or gen_grid.NBINS != 100
            or numint.OCCDROP != 1e-12 or TREUTLER_ETA.tolist() != manifest['grid_data']['treutler_eta']
            or gen_grid.MakeAngularGrid(302).tolist() != manifest['grid_data']['angular_xyzw']):
        raise ValueError('Resolved quadrature/screening/execution constants changed')
    with args.spice.open('rb') as stream:
        if hashlib.file_digest(stream, 'md5').hexdigest() != manifest['source_md5']:
            raise ValueError('SPICE checksum mismatch')
    import h5py
    with h5py.File(args.spice, 'r') as source:
        for frozen in manifest['records']:
            if extract(source[frozen['source_group']], frozen['conformer_index']) != frozen['source']:
                raise ValueError('Exact HDF5 extraction changed')
    result = dict(schema_version=1, kind='spice_production_replay', status='incomplete',
        manifest_sha256=content_hash(manifest), settings_sha256=content_hash(manifest['settings']),
        sources=sources, units=UNITS, moments=MOMENTS, exact_hdf5_reextraction=True, records=[])
    partial = args.output.with_suffix('.partial.json')
    for i, frozen in enumerate(manifest['records']):
        row = solve(frozen, manifest, args.dftd3_original)
        result['records'].append(row)
        atomic_json(partial, result)
        print(f"{i+1}/14 {frozen['source_group']}:{frozen['conformer_index']} converged", flush=True)
    result['status'] = 'complete'
    validate_replay(result, manifest)
    atomic_json(args.output, result)
    partial.unlink()


if __name__ == '__main__':
    main()
