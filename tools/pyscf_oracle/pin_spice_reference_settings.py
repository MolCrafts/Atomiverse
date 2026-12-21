#!/usr/bin/env python3
"""Independent offline SPICE settings controls; never registered with CTest.

PySCF 2.15.1 (Apache-2.0) algorithms called directly: dft/rks.py:get_veff,
radial/Becke grid response in grad/rks.py, df/incore.py:cholesky_eri,
df/grad/rhf.py:get_jk (including auxiliary response), df/addons.py:aug_etb,
grad/rhf.py:hcore_generator, scf/hf.py moments, dispersion/dftd3.py.
Historical source transplants and licenses: spice_historical_controls.py.
No native ATV output or SPICE-minus-oracle residual determines a bound.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from qualify_spice_reference_subset import QUANTITIES, difference, qualify
from spice_reference_sensitivity import paired_response, component_difference
from spice_production import atomic_json
from spice_historical_controls import (BS_RADII, TREUTLER_ETA, LibxcControl,
    audit_df, content_hash, dual_dispersion, filter_grid, historical_radial, historical_ecp,
    nested_union, response_gradient, scf_observables, sha256, shell_keys)

ROOT = Path(__file__).parent
SOURCE_ROOT = Path('/root/data/dft-loop/oracle-src')
BUILD_ROOT = Path('/root/data/dft-loop/build/spice-reference-settings')
BASE = dict(grid=[75, 302], partition='historical', auxiliary='universal',
            libxc='7.1.2', conv_tol=1e-11, conv_tol_grad=1e-7,
            screening=1e-12, metric='CD', lindep=1e-7, weight_cutoff=1e-15)
PANELS = {'historical-controls': BASE,
          'exact-jk': dict(BASE, auxiliary=None),
          'pyscf-partition': dict(BASE, partition='pyscf'),
          'radial-150': dict(BASE, grid=[150, 302]),
          'angular-974': dict(BASE, grid=[75, 974]),
          'joint-150-974': dict(BASE, grid=[150, 974]),
          'radial-200-974': dict(BASE, grid=[200, 974]),
          'tight-scf': dict(BASE, conv_tol=1e-13, conv_tol_grad=1e-9),
          'tight-screening': dict(BASE, screening=1e-15),
          'unfiltered-weights': dict(BASE, weight_cutoff=0.),
          'libxc-5.1.5': dict(BASE, libxc='5.1.5'),
          'libxc-6.2.2': dict(BASE, libxc='6.2.2'),
          'metric-eig-1e-7': dict(BASE, metric='eig'),
          'metric-eig-1e-10': dict(BASE, metric='eig', lindep=1e-10),
          'nested-etb-3': dict(BASE, auxiliary='etb-3', metric='eig'),
          'nested-etb-sqrt3': dict(BASE, auxiliary='etb-sqrt3', metric='eig')}
COMPARISONS = {
    'partition_radial': ('historical-controls', 'pyscf-partition'),
    'radial': ('historical-controls', 'radial-150'),
    'angular': ('historical-controls', 'angular-974'),
    'joint_grid': ('historical-controls', 'joint-150-974'),
    'radial_tail_measurement': ('joint-150-974', 'radial-200-974'),
    'scf': ('historical-controls', 'tight-scf'),
    'screening': ('historical-controls', 'tight-screening'),
    'weight_cutoff': ('historical-controls', 'unfiltered-weights'),
    'libxc_5_vs_7': ('historical-controls', 'libxc-5.1.5'),
    'libxc_6_vs_7': ('historical-controls', 'libxc-6.2.2'),
    'metric_algorithm': ('historical-controls', 'metric-eig-1e-7'),
    'metric_cutoff': ('metric-eig-1e-7', 'metric-eig-1e-10'),
    'universal_vs_exact_jk': ('exact-jk', 'historical-controls'),
    'etb3_vs_exact_jk': ('exact-jk', 'nested-etb-3'),
    'etb_sqrt3_vs_exact_jk': ('exact-jk', 'nested-etb-sqrt3'),
    'nested_augmentation': ('nested-etb-3', 'nested-etb-sqrt3')}


def validate_inputs(pins, provenance, sensitivity, pin_path, provenance_path):
    """Bind immutable identities, geometries, original observables and old study."""
    if provenance['pins_sha256'] != sha256(pin_path):
        raise ValueError('Provenance hash mismatch')
    if (sensitivity['input_sha256']['pins'] != sha256(pin_path) or
            sensitivity['input_sha256']['provenance'] != sha256(provenance_path)):
        raise ValueError('Retained study inputs changed')
    identities = lambda rows: [(r['source_group'], r['conformer_index']) for r in rows]
    keys = identities(pins['records'])
    if (len(keys) != 14 or len(set(keys)) != 14 or keys != identities(provenance['records'])
            or keys != identities(sensitivity['records'])):
        raise ValueError('Expected 14 distinct records in original order')
    if content_hash(pins) != content_hash(json.loads(pin_path.read_text())):
        raise ValueError('Changed immutable pin contents')
    qualify(pins, pins, provenance)  # Validates all retained stdout/geometry/quantization lanes.
    return keys


def summarize(panels, rounding):
    """Keep signed measurements and interactions separate from pending bounds."""
    comparisons = {}
    for name, (left, right) in COMPARISONS.items():
        if any(p not in panels or panels[p]['status'] != 'converged' for p in (left, right)):
            comparisons[name] = dict(status='pending', required_panels=[left, right])
            continue
        changes = {g: paired_response(panels[left]['geometries'][g], panels[right]['geometries'][g])
                   for g in ('rounded', 'recovered')}
        comparisons[name] = dict(status='measured', signed_changes=changes,
            geometry_interaction={q: component_difference(changes['rounded'][q], changes['recovered'][q])
                                  for q in QUANTITIES}, certified_remainder=None)
    grid_interaction = {'status': 'pending'}
    if all(comparisons[p]['status'] == 'measured' for p in ('radial', 'angular', 'joint_grid')):
        grid_interaction = dict(status='measured', signed_changes={})
        for g in ('rounded', 'recovered'):
            grid_interaction['signed_changes'][g] = {
                q: (np.asarray(comparisons['joint_grid']['signed_changes'][g][q])
                    - np.asarray(comparisons['radial']['signed_changes'][g][q])
                    - np.asarray(comparisons['angular']['signed_changes'][g][q])).tolist()
                for q in QUANTITIES}
    # Every unsupported remainder has the observable's full shape; no scalar
    # maximum, triangle sum of measured differences or last increment is a bound.
    budgets = {}
    for q in QUANTITIES:
        value = np.asarray(rounding[q])
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('Invalid output-rounding bound')
        shape = value.shape
        pending = np.full(shape, None, dtype=object).tolist()
        budgets[q] = dict(output_rounding=dict(status='supported', bound=rounding[q],
                             justification='export dtype nearest-rounding half ULP'),
                         geometry_response=dict(status='measured', remainder_bound=pending),
                         grid_scf=dict(status='pending', bound=pending),
                         auxiliary_fitting=dict(status='pending', bound=pending),
                         historical_model=dict(status='pending', bound=pending),
                         unmeasured_interactions=dict(status='pending', bound=pending),
                         total_bound=pending)
    return dict(comparisons=comparisons, radial_angular_interaction=grid_interaction,
                componentwise_uncertainty=budgets, spice_acceptance='pending')


def make_mol(record, xyz):
    from pyscf import gto
    symbols = [gto.mole._symbol(z) for z in record['atomic_numbers']]
    basis = dict.fromkeys(sorted(set(symbols)), 'def2-tzvppd')
    ecp = {s: name for s, name in basis.items() if gto.charge(s) > 36}
    return gto.M(atom=list(zip(symbols, xyz)), basis=basis, ecp=ecp, unit='Bohr',
                 charge=record['charge'], spin=record['spin'], cart=False, verbose=0)


def auxiliary_series(mol):
    from pyscf import df, gto
    universal = {s: gto.basis.load('def2-universal-jkfit', s) for s in sorted(set(mol.elements))}
    coarse = nested_union(universal, df.addons.aug_etb(mol, beta=3.))
    fine = nested_union(coarse, df.addons.aug_etb(mol, beta=np.sqrt(3.)))
    series = dict(universal=universal, **{'etb-3': coarse, 'etb-sqrt3': fine})
    audits = {}
    previous = None
    for name, basis in series.items():
        auxmol = df.addons.make_auxmol(mol, basis)
        if any(not shell_keys(basis[s]).issubset(shell_keys(auxmol._basis[s])) for s in basis):
            raise ValueError('Auxiliary construction discarded requested shells')
        if previous and any(not shell_keys(previous[s]).issubset(shell_keys(basis[s])) for s in basis):
            raise ValueError('Non-nested auxiliary union')
        audits[name] = dict(basis_sha256=content_hash(basis), parsed_sha256=content_hash(auxmol._basis),
                           shells={s: len(basis[s]) for s in basis}, nao=auxmol.nao,
                           retained_all_previous_shells=True, basis=basis)
        previous = basis
    if len({a['basis_sha256'] for a in audits.values()}) != 3:
        raise ValueError('Auxiliary aliases cannot be refinements')
    return series, audits


def solve(record, xyz, settings, library, series):
    from pyscf import dft
    from pyscf.dft import radi, gen_grid, libxc
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    mol = make_mol(record, xyz)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlc, mf.disp = False, None
    if settings['auxiliary'] is not None:
        mf = mf.density_fit(auxbasis=series[settings['auxiliary']], only_dfj=False)
        mf.with_df = audit_df(mol, series[settings['auxiliary']], settings['metric'], settings['lindep'])
    mf.conv_tol, mf.conv_tol_grad = settings['conv_tol'], settings['conv_tol_grad']
    mf.direct_scf_tol, mf.max_cycle, mf.small_rho_cutoff = settings['screening'], 200, 0
    mf.max_memory = 4000
    mf.grids.atom_grid = tuple(settings['grid'])
    mf.grids.prune = None
    mf.grids.radi_method = historical_radial if settings['partition'] == 'historical' else radi.treutler_ahlrichs
    mf.grids.atomic_radii = BS_RADII if settings['partition'] == 'historical' else radi.BRAGG_RADII
    mf.grids.radii_adjust = radi.treutler_atomic_radii_adjust
    mf.grids.becke_scheme, mf.grids.alignment = gen_grid.original_becke, 1
    libxc.define_xc_(mf._numint, library, xctype='MGGA',
                    hyb=sum(library.rsh[1:]), rsh=library.rsh)
    mf.grids.build()
    grid = filter_grid(mf.grids, settings['weight_cutoff'])
    energy = mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF not converged in 200 cycles')
    gradient = response_gradient(mf, settings['weight_cutoff'],
        settings['metric'] if settings['auxiliary'] is not None else None, settings['lindep'])
    dispersion = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
    result = dict(converged=True, cycles=mf.cycles, nao=mol.nao, nelectron=mol.nelectron,
        orbital_basis_sha256=content_hash(mol._basis), ecp_sha256=content_hash(mol._ecp),
        geometry_sha256=content_hash(xyz), **scf_observables(mf, energy, gradient, dispersion),
        grid=grid)
    if settings['auxiliary'] is not None:
        result['metrics'] = {'full': mf.with_df.metric_audit,
                            'erf_0.3': mf.with_df._rsh_df['0.300000'].metric_audit}
        # Same accepted density: compare complete J and both K matrices with the
        # exact PySCF operator, independently of self-consistent density changes.
        from pyscf.scf import hf
        dm = mf.make_rdm1()
        je, ke = hf.get_jk(mol, dm, hermi=1)
        _, kle = hf.get_jk(mol, dm, hermi=1, with_j=False, omega=.3)
        j, k = mf.get_jk(mol, dm)
        kl = mf.get_k(mol, dm, omega=.3)
        result['fixed_density_exact_jk'] = dict(
            full_j_max_abs=difference(je, j), full_k_max_abs=difference(ke, k),
            erf_k_max_abs=difference(kle, kl),
            signed_j_energy=float(np.einsum('ij,ji', dm, j-je)*.5),
            signed_full_k_energy=float(-.15*np.einsum('ij,ji', dm, k-ke)*.25),
            signed_erf_k_energy=float(-.85*np.einsum('ij,ji', dm, kl-kle)*.25))
    for key in ('total_energy', 'gradient', 'scf_dipole', 'scf_quadrupole_raw'):
        if not np.isfinite(result[key]).all():
            raise ValueError(f'Nonfinite observable: {key}')
    return result


def ecp_matrix_audit(mol):
    """Displaced ECP matrices vs PySCF analytic hcore_generator ECP terms.

    Both orbital and ECP centers move; hcore_generator's iprinv plus basis
    ipnuc row/column contributions are used without changing their signs.
    """
    from pyscf import gto
    if not mol.has_ecp():
        return dict(status='not_applicable')
    xyz = mol.atom_coords()
    basis_derivative = -mol.intor('ECPscalar_ipnuc', comp=3)
    slices = mol.aoslice_by_atom()
    ecp_atoms = set(mol._ecpbas[:, gto.ATOM_OF])
    result = dict(status='measured', historical_displacement_bound=None,
                  historical_stencil=dict(step_bohr=1e-4, order=4,
                    source='Psi4 v1.4.1 driver/procrouting/proc.py:run_scf_gradient'), displacements=[])
    for atom in range(mol.natm):
        derivative = np.zeros_like(basis_derivative)
        if atom in ecp_atoms:
            with mol.with_rinv_at_nucleus(atom):
                derivative += mol.intor('ECPscalar_iprinv', comp=3)
        p0, p1 = slices[atom, 2:]
        derivative[:, p0:p1] += basis_derivative[:, p0:p1]
        derivative += derivative.transpose(0, 2, 1).copy()
        for step in (1e-3, 5e-4, 1e-4):
            errors, five_point_errors = [], []
            for axis in range(3):
                plus, minus = xyz.copy(), xyz.copy()
                plus[atom, axis] += step
                minus[atom, axis] -= step
                ep = mol.set_geom_(plus, unit='Bohr', inplace=False).intor('ECPscalar')
                em = mol.set_geom_(minus, unit='Bohr', inplace=False).intor('ECPscalar')
                plus[atom, axis] += step
                minus[atom, axis] -= step
                ep2 = mol.set_geom_(plus, unit='Bohr', inplace=False).intor('ECPscalar')
                em2 = mol.set_geom_(minus, unit='Bohr', inplace=False).intor('ECPscalar')
                errors.append(difference((ep-em)/(2*step), derivative[axis]))
                five_point_errors.append(difference((em2+8*ep-8*em-ep2)/(12*step), derivative[axis]))
            result['displacements'].append(dict(atom=atom, step_bohr=step, three_point_matrix_max_abs_errors=errors,
                                                historical_five_point_matrix_max_abs_errors=five_point_errors))
    return result


def historical_basis_audit(elements, source_root):
    from pyscf import gto
    from pyscf.gto.basis import parse_gaussian
    audit = {}
    for version in ('1.4.1', '1.8.1'):
        root = source_root / f'psi4-v{version}'
        row = dict(source_sha256={}, elements={}, ecp_comparison={})
        for name in ('def2-tzvppd.gbs', 'def2-universal-jkfit.gbs', 'cubature.cc'):
            row['source_sha256'][name] = sha256(root/name)
        source = (root/'cubature.cc').read_text()
        for label, table in (('BSRadius', BS_RADII), ('TreutlerEta', TREUTLER_ETA)):
            literal = re.search(r'\b'+label+r'\s*=\s*\{(.*?)\};', source, re.S).group(1)
            literal = re.sub(r'//[^\n]*', '', literal)
            numbers = [float(x) for x in literal.split(',') if x.strip()]
            if numbers[:len(table)] != table.tolist():
                raise ValueError(f'Historical source table changed: {version}/{label}')
        for s in elements:
            entry = {}
            for name, installed in (('def2-tzvppd', 'def2-tzvppd'), ('def2-universal-jkfit', 'def2-universal-jkfit')):
                old = parse_gaussian.load(str(root/(name+'.gbs')), s)
                new = gto.basis.load(installed, s)
                entry[name] = dict(historical_sha256=content_hash(old), installed_sha256=content_hash(new),
                                   parsed_equal=(old == new))
            row['elements'][s] = entry
        historical = historical_ecp((root/'def2-tzvppd.gbs').read_text(), 'I')
        installed = gto.basis.load_ecp('def2-tzvppd', 'I')
        row['ecp_comparison'] = dict(element='I', core_electrons=historical[0],
            historical_sha256=content_hash(historical), installed_sha256=content_hash(installed),
            parsed_equal=(historical == installed))
        audit[version] = row
    return audit


def libraries(build_root):
    from pyscf import dft
    import pyscf
    site = Path(pyscf.__file__).parent
    paths = {'7.1.2': site/'lib/deps/lib/libxc.so'}
    paths.update({v: build_root/f'oracle-libxc-{v}/libxc.so' for v in ('5.1.5', '6.2.2')})
    result = {v: LibxcControl(p, v) for v, p in paths.items()}
    # Offline adapter validation against installed PySCF's own C bridge. It is
    # done before accepting any new SCF result; this is not a CTest engine call.
    rho = np.array([[1., .2, .02, 1e-8], [.2, .03, -.04, 1e-9],
                    [.1, -.02, .01, -2e-9], [-.1, .01, .02, 1e-9],
                    [.8, .1, .05, 1e-8]])
    reference = dft.libxc.eval_xc('wb97m-v', rho, deriv=1)
    actual = result['7.1.2']('wb97m-v', rho)
    errors = [difference(reference[0], actual[0])]
    errors.extend(difference(reference[1][i], actual[1][i]) for i in (0,1,3))
    if max(errors) > 1e-12:
        raise ValueError('libxc adapter does not reproduce installed PySCF')
    return result, dict(max_absolute_errors=errors, limit=1e-12,
                        independent_bridge='PySCF LIBXC_eval_xc')


def study_record(payload):
    i, record, archive, qual, build_root, executable, part, metadata_hash = payload
    controls, _ = libraries(build_root)
    def checkpoint():
        atomic_json(part, dict(metadata_sha256=metadata_hash, record=row))
    identity = dict(source_group=record['source_group'], conformer_index=record['conformer_index'])
    xyzs = dict(rounded=record['spice']['conformations']['value'],
                recovered=np.asarray(archive['matches'][0]['molecule']['geometry']).reshape(-1,3).tolist())
    mol = make_mol(record, xyzs['recovered'])
    series, basis_audit = auxiliary_series(mol)
    if part.exists():
        saved = json.loads(part.read_text())
        if saved['metadata_sha256'] != metadata_hash:
            raise ValueError('Record checkpoint metadata changed')
        row = saved['record']
        if any(row[k] != v for k,v in identity.items()) or row['auxiliary_bases'] != basis_audit:
            raise ValueError('Resume record identity/basis mismatch')
    else:
        row = dict(identity, original_record_sha256=content_hash(record),
                   recovered_settings=qual['recovered_settings'], auxiliary_bases=basis_audit,
                   panels={}, independent_dispersion={}, ecp_matrix_derivatives={})
    for label, xyz in xyzs.items():
        if label not in row['independent_dispersion']:
            geom_mol = make_mol(record, xyz)
            row['independent_dispersion'][label] = dual_dispersion(geom_mol, executable)
            row['ecp_matrix_derivatives'][label] = ecp_matrix_audit(geom_mol)
            checkpoint()
    for name, settings in PANELS.items():
        entry = row['panels'].setdefault(name, dict(status='pending', geometries={}))
        if entry['status'] == 'converged':
            continue
        for label, xyz in xyzs.items():
            if label not in entry['geometries']:
                entry['geometries'][label] = solve(record, xyz, settings, controls[settings['libxc']], series)
                checkpoint()
        entry['geometry_response'] = paired_response(entry['geometries']['rounded'], entry['geometries']['recovered'])
        entry['status'] = 'converged'
        checkpoint()
        print(f"{i+1}/14 {identity['source_group']}:{identity['conformer_index']} {name} converged", flush=True)
    row['analysis'] = summarize(row['panels'], qual['output_rounding_half_widths'])
    # Preserve direct SPICE comparisons as observations, outside the budget.
    chosen = 'libxc-'+qual['recovered_settings']['libxc_version']
    row['spice_comparison_measurements'] = {
        q: component_difference(record['spice'][src]['value'], row['panels'][chosen]['geometries']['recovered'][key])
        for q,(src,key,_) in QUANTITIES.items()}
    checkpoint()
    for control in controls.values():
        control.close()
    return i, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pins', type=Path, default=ROOT/'pins/spice_reference_subset.json')
    parser.add_argument('--provenance', type=Path, default=ROOT/'pins/spice_reference_provenance.json')
    parser.add_argument('--sensitivity', type=Path, default=ROOT/'pins/spice_reference_sensitivity.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, default=SOURCE_ROOT)
    parser.add_argument('--build-root', type=Path, default=BUILD_ROOT)
    parser.add_argument('--dftd3-original', type=Path, default=Path('/root/data/dft-loop/bin/dftd3-original'))
    parser.add_argument('--workers', type=int, default=1, choices=range(1, 5))
    parser.add_argument('--resume', action='store_true', help='Resume matching hashed partial evidence only')
    args = parser.parse_args()
    pins, provenance, sensitivity = (json.loads(p.read_text()) for p in (args.pins, args.provenance, args.sensitivity))
    validate_inputs(pins, provenance, sensitivity, args.pins, args.provenance)
    qualification = qualify(pins, pins, provenance)
    import pyscf
    from pyscf import dft, gto
    site = Path(pyscf.__file__).parent
    sources = ['dft/rks.py', 'dft/radi.py', 'dft/gen_grid.py', 'grad/rks.py', 'grad/rhf.py',
               'df/df_jk.py', 'df/incore.py', 'df/addons.py', 'df/autoaux.py', 'df/grad/rhf.py',
               'df/grad/rks.py', 'scf/hf.py', 'dispersion/dftd3.py', 'dft/libxc.py', 'lib/dft/libxc_itrf.c']
    controls, adapter = libraries(args.build_root)
    metadata = dict(schema_version=1, kind='offline_settings_evidence', cuda_scope='none',
        input_sha256=dict(pins=sha256(args.pins), provenance=sha256(args.provenance),
                          retained_sensitivity=sha256(args.sensitivity), generator=sha256(__file__),
                          controls=sha256(ROOT/'spice_historical_controls.py')),
        pyscf_version=pyscf.__version__, installed_libxc_version=dft.libxc.__version__,
        pyscf_source_sha256={name: sha256(site/name) for name in sources},
        libraries={v: c.metadata() for v,c in controls.items()}, adapter_validation=adapter,
        historical_basis=historical_basis_audit(sorted({gto.mole._symbol(z) for r in pins['records'] for z in r['atomic_numbers']}), args.source_root),
        historical_ecp_stencil_source_sha256=sha256(args.source_root/'psi4-v1.4.1/psi4/driver/procrouting/proc.py'),
        panels=PANELS, pyscf_reproducibility_limits={q: x[2] for q,x in QUANTITIES.items()},
        moment_convention=dict(origin_bohr=[0.,0.,0.], raw_cartesian=True, half_factor=False,
                               charges='effective ECP ionic charges', density='spin summed'),
        spice_acceptance='pending', spice_acceptance_bounds=None,
        pending_evidence=['independently justified infinite-grid and SCF remainders',
            'geometry-response remainder beyond finite paired measurements',
            'auxiliary fitting remainder and cutoff/projector derivative effects',
            'Psi4 fitting condition 1e-10 is not PySCF absolute metric cutoff 1e-10',
            'historical angular orientation and its moving-grid derivative',
            'historical screening/blocking/density threshold equivalence',
            'historical ECP engine and numerical-gradient displacement remainder',
            'historical dispersion implementation residual and unmeasured interactions'])
    partial = args.output.with_suffix('.partial.json')
    result = dict(metadata, records=[])
    if args.resume and partial.exists():
        saved = json.loads(partial.read_text())
        if {k:v for k,v in saved.items() if k != 'records'} != metadata:
            raise ValueError('Resume metadata/source mismatch')
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    parts = args.output.with_suffix('.parts')
    if parts.exists() and not args.resume:
        raise ValueError('Existing record checkpoints require --resume')
    parts.mkdir(parents=True, exist_ok=True)
    metadata_hash = content_hash(metadata)
    jobs = [(i, record, archive, qual, args.build_root,
             args.dftd3_original, parts/f'{i:02d}.json', metadata_hash)
            for i,(record,archive,qual) in enumerate(zip(
                pins['records'], provenance['records'], qualification['records']))]
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = [executor.submit(study_record, job) for job in jobs]
        for future in as_completed(futures):
            index, row = future.result()
            records[index] = row
            result['records'] = [records[k] for k in sorted(records)]
            atomic_json(partial, result)
    result['records'] = [records[i] for i in range(14)]
    if len(result['records']) != 14 or any(
            set(row['panels']) != set(PANELS) or any(p['status'] != 'converged' for p in row['panels'].values())
            for row in result['records']):
        raise ValueError('Incomplete settings evidence')
    atomic_json(partial, result)
    partial.replace(args.output)
    for part in parts.glob('*.json'):
        part.unlink()
    parts.rmdir()
    for control in controls.values():
        control.close()


if __name__ == '__main__':
    main()
