"""Pure validation and componentwise reporting for the fixed SPICE replay.

No engine imports. Unit factors: Atomiverse core/units.h (PySCF nist values).
Raw moments: PySCF 2.15.1 scf/hf.py before quad_moment's half/traceless map
(Apache-2.0); SPICE/Psi4 v1.8.1 oeprop.cc default zero origin (LGPL-3.0).
"""
import json
from pathlib import Path

import numpy as np

from spice_historical_controls import content_hash

LIMITS = dict(energy=1e-6, force=1e-5, dipole=1e-5, raw_quadrupole=1e-4)
UNITS = dict(geometry='bohr', energy='hartree', force='hartree/bohr',
             dipole='elementary_charge*bohr', raw_quadrupole='elementary_charge*bohr^2')
MOMENTS = dict(origin_bohr=[0., 0., 0.], quadrupole='raw Cartesian, no half factor',
               charges='effective ECP ionic charges', density='spin summed')
ANGSTROM_IN_BOHR = 1.8897261245650618
HARTREE_IN_EV = 27.211386245988


def atomic_json(path, value):
    """Publish JSON only after successful serialization; replace atomically."""
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(text)
    temporary.replace(path)


def array(value, shape):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'Nonfinite observable or malformed shape; expected {shape}')
    return result


def identities(rows):
    return [(r['source_group'], r['conformer_index']) for r in rows]


def validate_manifest(manifest):
    if (manifest['schema_version'] != 1 or manifest['kind'] != 'spice_production_manifest'
            or manifest['units'] != UNITS or manifest['moments'] != MOMENTS
            or manifest['native_limits'] != LIMITS):
        raise ValueError('Changed production schema, units, moments or limits')
    rows = manifest['records']
    keys = identities(rows)
    if len(keys) != 14 or len(set(keys)) != 14:
        raise ValueError('Expected exactly 14 unique production records')
    for row in rows:
        source = row['source']
        if ((source['source_group'], source['conformer_index']) !=
                (row['source_group'], row['conformer_index'])
                or source['charge'] != 0 or source['spin'] != 0):
            raise ValueError('Changed production source identity')
        n = len(source['atomic_numbers'])
        array(source['spice']['conformations']['value'], (n, 3))
        for name, key, shape in [('energy', 'dft_total_energy', ()),
                ('force', 'dft_total_gradient', (n, 3)), ('dipole', 'scf_dipole', (3,)),
                ('raw_quadrupole', 'scf_quadrupole', (3, 3))]:
            field = source['spice'][key]
            if field['units'] != UNITS[name]:
                raise ValueError('Changed HDF5 observable units')
            array(field['value'], shape)
        if source['spice']['conformations']['units'] != UNITS['geometry']:
            raise ValueError('Changed source geometry units')
        if row['source_sha256'] != content_hash(source):
            raise ValueError('Changed original HDF5 extraction')


def ordered_records(document, manifest):
    rows = document['records']
    if identities(rows) != identities(manifest['records']):
        raise ValueError('Missing, duplicate, reordered or changed production identities')
    return rows


def oracle_values(row, n):
    return dict(energy=array(row['total_energy'], ()),
                force=-array(row['gradient'], (n, 3)),
                dipole=array(row['scf_dipole'], (3,)),
                raw_quadrupole=array(row['scf_quadrupole_raw'], (3, 3)))


def validate_replay(document, manifest):
    validate_manifest(manifest)
    if (document['kind'] != 'spice_production_replay' or document['status'] != 'complete'
            or document['manifest_sha256'] != content_hash(manifest)
            or document['settings_sha256'] != content_hash(manifest['settings'])
            or document['sources'] != manifest['sources'] or document['units'] != UNITS
            or document['moments'] != MOMENTS):
        raise ValueError('Incomplete or changed production replay configuration')
    for row, frozen in zip(ordered_records(document, manifest), manifest['records']):
        source = frozen['source']
        n = len(source['atomic_numbers'])
        if (row['source_sha256'] != frozen['source_sha256']
                or row['geometry_sha256'] != content_hash(source['spice']['conformations']['value'])
                or row['solver_identity'] != frozen['solver_identity']
                or row['grid'] != frozen['grid']):
            raise ValueError('Changed geometry, basis/ECP, SCF identity or grid')
        if (row['converged'] is not True or type(row['cycles']) is not int
                or not 0 < row['cycles'] <= manifest['settings']['scf']['max_cycle']):
            raise ValueError('Nonconverged production SCF')
        values = oracle_values(row, n)
        scf = array(row['scf_energy'], ())
        dispersion = array(row['dispersion_energy'], ())
        if abs(values['energy']-scf-dispersion) > 1e-10:
            raise ValueError('Dispersion must be added exactly once')
        for kernel, policy in frozen['metrics'].items():
            actual = row['metrics'][kernel]
            if any(actual[key] != value for key, value in policy.items()):
                raise ValueError('Changed full/erf metric method or actual rank')
            if not np.isfinite([actual['minimum_eigenvalue'], actual['maximum_eigenvalue']]).all():
                raise ValueError('Nonfinite metric')
        dual = row['independent_dispersion']
        first, other = dual['pyscf'], dual['original_program']
        if (abs(array(first['energy_hartree'], ())-dispersion) > 1e-14
                or abs(array(first['energy_hartree'], ())-array(other['energy_hartree'], ())) > 1e-8
                or np.max(np.abs(array(first['gradient_hartree_per_bohr'], (n, 3))
                    - array(other['gradient_hartree_per_bohr'], (n, 3)))) > 1e-7):
            raise ValueError('Independent D3 energy/gradient disagreement')
        # Freeze that the oracle derivative contains that correction once, too.
        if np.max(np.abs(array(row['scf_gradient'], (n, 3))
                + array(first['gradient_hartree_per_bohr'], (n, 3))
                - array(row['gradient'], (n, 3)))) > 1e-12:
            raise ValueError('Dispersion gradient must be added exactly once')


def normalize_native(row, units, moments, frozen):
    """Normalize public Frame values (eV, Angstrom, forces) or atomic units."""
    if moments != MOMENTS:
        raise ValueError('Require raw zero-origin quadrupoles, no half/traceless conversion')
    allowed = {
        'geometry': {'bohr': 1., 'angstrom': ANGSTROM_IN_BOHR},
        'energy': {'hartree': 1., 'eV': 1./HARTREE_IN_EV},
        'force': {'hartree/bohr': 1., 'eV/angstrom': 1./HARTREE_IN_EV/ANGSTROM_IN_BOHR},
        'dipole': {'elementary_charge*bohr': 1., 'elementary_charge*angstrom': ANGSTROM_IN_BOHR},
        'raw_quadrupole': {'elementary_charge*bohr^2': 1.,
                          'elementary_charge*angstrom^2': ANGSTROM_IN_BOHR**2}}
    if set(units) != set(allowed) or any(units[k] not in allowed[k] for k in allowed):
        raise ValueError('Unsupported or missing native units')
    factor = {k: allowed[k][units[k]] for k in allowed}
    source = frozen['source']
    n = len(source['atomic_numbers'])
    if (row['atomic_numbers'] != source['atomic_numbers'] or row['charge'] != source['charge']
            or row['spin'] != source['spin'] or row['converged'] is not True):
        raise ValueError('Changed native identity or nonconvergence')
    geometry = array(row['geometry'], (n, 3))*factor['geometry']
    if not np.allclose(geometry, source['spice']['conformations']['value'], rtol=0, atol=2e-14):
        raise ValueError('Changed native geometry')
    return dict(energy=array(row['total_energy'], ())*factor['energy'],
                force=array(row['forces'], (n, 3))*factor['force'],
                dipole=array(row['scf_dipole'], (3,))*factor['dipole'],
                raw_quadrupole=array(row['scf_quadrupole_raw'], (3, 3))*factor['raw_quadrupole'])


def component_report(candidate, reference, limits=None):
    """Signed candidate-minus-reference arrays and maximum absolute components."""
    result = {}
    for key in LIMITS:
        left = array(candidate[key], np.shape(reference[key]))
        right = array(reference[key], left.shape)
        signed = left-right
        maximum = float(np.max(np.abs(signed)))
        result[key] = dict(signed=signed.tolist(), max_abs=maximum)
        if limits is not None:
            result[key].update(limit=limits[key], passed=maximum <= limits[key])
    return result


def production_report(reference, manifest, replay=None, native=None):
    validate_replay(reference, manifest)
    if replay is not None:
        validate_replay(replay, manifest)
    if native is not None:
        if (native['kind'] != 'spice_native_results' or native['status'] != 'complete'
                or native['backend'] not in ('cpu', 'cuda')
                or native['manifest_sha256'] != content_hash(manifest)
                or native['settings_sha256'] != content_hash(manifest['settings'])):
            raise ValueError('Incomplete or changed native production configuration')
        ordered_records(native, manifest)
    result = dict(kind='spice_production_report', manifest_sha256=content_hash(manifest),
        units=UNITS, moments=MOMENTS, limits=LIMITS, hdf5_residuals_are_gates=False,
        oracle_replay='incomplete' if replay is None else 'passed',
        native_acceptance='incomplete' if native is None else 'passed', records=[])
    if native is not None:
        result['native_backend'] = native['backend']
    for i, (row, frozen) in enumerate(zip(reference['records'], manifest['records'])):
        source = frozen['source']
        n = len(source['atomic_numbers'])
        values = oracle_values(row, n)
        spice = source['spice']
        stored = dict(energy=spice['dft_total_energy']['value'],
            force=-np.asarray(spice['dft_total_gradient']['value']),
            dipole=spice['scf_dipole']['value'], raw_quadrupole=spice['scf_quadrupole']['value'])
        output = dict(source_group=row['source_group'], conformer_index=row['conformer_index'],
                      pyscf_minus_hdf5=component_report(values, stored))
        if replay is not None:
            output['replay_minus_pyscf'] = component_report(oracle_values(replay['records'][i], n), values, LIMITS)
            if not all(v['passed'] for v in output['replay_minus_pyscf'].values()):
                result['oracle_replay'] = 'failed'
        if native is not None:
            normalized = normalize_native(native['records'][i], native['units'], native['moments'], frozen)
            output['native_minus_pyscf'] = component_report(normalized, values, LIMITS)
            output['native_minus_hdf5'] = component_report(normalized, stored)
            if not all(v['passed'] for v in output['native_minus_pyscf'].values()):
                result['native_acceptance'] = 'failed'
        result['records'].append(output)
    labels = ['pyscf_minus_hdf5']
    if replay is not None:
        labels.append('replay_minus_pyscf')
    if native is not None:
        labels.extend(['native_minus_pyscf', 'native_minus_hdf5'])
    result['max_abs'] = {label: {key: max(r[label][key]['max_abs'] for r in result['records'])
                                for key in LIMITS} for label in labels}
    return result
