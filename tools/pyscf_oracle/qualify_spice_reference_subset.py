#!/usr/bin/env python3
"""Compare stored SPICE observables directly; no engine imports or execution.

Numerical cross-engine differences are measurements, never acceptance bounds.
Default CLI: fixed production replay/report (report_spice_production_replay.py).
--historical-level3 explicitly selects the retained legacy study below.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from recover_spice_reference_provenance import matches, output_rounding_half_width
from spice_production import atomic_json

# Historical level-3 reproducibility limits only; production uses spice_production.LIMITS.
QUANTITIES = {
    'energy': ('dft_total_energy', 'total_energy', 1e-6),
    'gradient': ('dft_total_gradient', 'gradient', 3e-6),
    'dipole': ('scf_dipole', 'scf_dipole', 1e-5),
    'raw_quadrupole': ('scf_quadrupole', 'scf_quadrupole_raw', 1e-5),
}


def difference(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Nonfinite observable or changed shape')
    return float(np.max(np.abs(left - right)))


def qualify(retained, candidate, provenance):
    """Require exact source/provenance and numerical, not bytewise, SCF replay."""
    for key in ('source_md5', 'manifest_sha256', 'generator_sha256', 'settings'):
        if retained[key] != candidate[key]:
            raise ValueError(f'Changed pin configuration: {key}')
    keys = lambda records: [(r['source_group'], r['conformer_index']) for r in records]
    identities = keys(retained['records'])
    if (not identities or len(set(identities)) != len(identities)
            or identities != keys(candidate['records']) or identities != keys(provenance['records'])):
        raise ValueError('Changed record identities or order')
    result = {'spice_acceptance': 'pending', 'spice_acceptance_bounds': None,
              'pending_evidence': ['independently justified grid/SCF convergence bounds',
                                   'independently justified geometry-response uncertainty bounds',
                                   'residual density-fitting/grid/engine-version uncertainty'],
              'pyscf_reproducibility_limits': {k: v[2] for k, v in QUANTITIES.items()},
              'records': []}
    for old, new, archive in zip(retained['records'], candidate['records'], provenance['records']):
        if {k: v for k, v in old.items() if k != 'pyscf'} != {k: v for k, v in new.items() if k != 'pyscf'}:
            raise ValueError('Changed source extraction')
        for key in ('pyscf_version', 'basis_map', 'ecp_map', 'nao', 'nelectron'):
            if old['pyscf'][key] != new['pyscf'][key]:
                raise ValueError(f'Changed SCF identity: {key}')
        if not old['pyscf']['converged'] or not new['pyscf']['converged']:
            raise ValueError('Unconverged pin')
        if len(archive['matches']) != 1:
            raise ValueError('Ambiguous or absent archive match')
        match = archive['matches'][0]
        geometry = np.asarray(match['molecule']['geometry']).reshape(-1, 3)
        energies = re.findall(r'^\s*Total Energy\s*=\s*([-+0-9.]+)', match['stdout'], re.M)
        if len(energies) != 1 or not matches(new, geometry, float(energies[0])):
            raise ValueError('Archive geometry/energy does not reproduce extraction')
        tables = re.findall(r'Geometry \(in Bohr\).*?Mass(.*?)(?:\n\s*\n)',
                            match['stdout'], re.S)
        if not tables:
            raise ValueError('Missing working-frame geometry')
        for table in tables:
            rows = re.findall(r'^\s*([A-Z][a-zA-Z]?)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)\s+[-+0-9.]+', table, re.M)
            if ([row[0].title() for row in rows] != match['molecule']['symbols']
                    or difference([[float(x) for x in row[1:]] for row in rows], geometry) > 5e-12):
                raise ValueError('Changed working-frame geometry')
        if hashlib.sha256(match['stdout'].encode()).hexdigest() != match['stdout_sha256']:
            raise ValueError('Changed retained stdout')
        displacement = geometry - np.asarray(new['spice']['conformations']['value'])
        if difference(displacement, match['geometry_rounding_displacement_bohr']) != 0:
            raise ValueError('Changed geometry displacement')
        measured, replay, rounding = {}, {}, {}
        for name, (source_key, pin_key, limit) in QUANTITIES.items():
            field = new['spice'][source_key]
            measured[name] = difference(field['value'], new['pyscf'][pin_key])
            replay[name] = difference(old['pyscf'][pin_key], new['pyscf'][pin_key])
            if replay[name] > limit:
                raise ValueError(f'PySCF reproducibility failed: {name}')
            expected = output_rounding_half_width(field['value'], field['dtype'])
            rounding[name] = expected.tolist()
            if difference(expected, archive['output_rounding_half_widths'][source_key]) != 0:
                raise ValueError('Changed output quantization')
        stdout = match['stdout']
        def setting(pattern):
            values = {value.strip() for value in re.findall(pattern, stdout, re.M)}
            if len(values) != 1:
                raise ValueError(f'Missing or inconsistent retained setting: {pattern}')
            return values.pop()
        actual_settings = {
            'psi4_version': setting(r'Psi4 (1\.[0-9.]+) release'),
            'radial_scheme': setting(r'Radial Scheme\s*=\s*(\w+)'),
            'nuclear_scheme': setting(r'Nuclear Scheme\s*=\s*(\w+)'),
            'pruning': setting(r'Pruning Scheme\s*=\s*(\w+)'),
            'radial_points': int(setting(r'Radial Points\s*=\s*(\d+)')),
            'spherical_points': int(setting(r'Spherical Points\s*=\s*(\d+)')),
            'spherical_harmonics': setting(r'Spherical Harmonics\?:\s*(\w+)'),
            'density_fitting': 'DFJKGrad: Density-Fitted SCF Gradients' in stdout,
            'auxiliary_basis': setting(r'Auxiliary Basis Set <=\s+Basis Set:[^\n]+\n\s*Blend:\s*([^\n]+)'),
            'schwarz_cutoff': float(setting(r'Schwarz Cutoff:\s*([0-9.Ee+-]+)')),
            'fitting_condition': float(setting(r'Fitting Condition:\s*([0-9.Ee+-]+)')),
            'libxc_version': setting(r'^\s*Version ([0-9.]+)\s*$'),
            'xc_density_threshold': float(setting(r'XC_HYB_MGGA_XC_WB97M_V:\s*([0-9.Ee+-]+)')),
            'weights_tolerance': float(setting(r'Weights Tolerance\s*=\s*([0-9.Ee+-]+)')),
            'ecp_gradient': ('numerical in retained Psi4 stdout'
                             if 'Adding ECP gradient terms (computed numerically)' in stdout
                             else 'no ECP gradient addition in retained stdout'),
            'd3bj_parameters': {k: float(setting(r'^\s*' + k + r'\s*=\s*([0-9.]+)'))
                                for k in ('s6', 's8', 'a1', 'a2')},
            'atm': 'not explicit in stdout; disabled for D3BJ by retained QCEngine source',
        }
        result['records'].append({'source_group': new['source_group'],
            'recovered_settings': actual_settings,
            'output_rounding_half_widths': rounding,
            'conformer_index': new['conformer_index'], 'archive_record_id': match['record_id'],
            'spice_pyscf_max_absolute_difference': measured,
            'pyscf_replay_max_absolute_difference': replay,
            'max_geometry_displacement_bohr': float(np.max(np.abs(displacement)))})
    for label in ('spice_pyscf_max_absolute_difference', 'pyscf_replay_max_absolute_difference'):
        result[label] = {q: max(r[label][q] for r in result['records']) for q in QUANTITIES}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).parent
    parser.add_argument('--historical-level3', action='store_true', help='Select the retained level-3 study')
    parser.add_argument('--retained', type=Path, default=root / 'pins/spice_reference_subset.json')
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--provenance', type=Path, default=root / 'pins/spice_reference_provenance.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spice', type=Path, help='Also require exact re-extraction from original HDF5')
    args = parser.parse_args()
    paths = (args.retained, args.candidate, args.provenance)
    inputs = [json.loads(p.read_text()) for p in paths]
    if inputs[2]['pins_sha256'] != hashlib.sha256(args.retained.read_bytes()).hexdigest():
        raise ValueError('Provenance does not identify retained pins')
    result = qualify(*inputs)
    if args.spice:
        import h5py
        from pin_spice_reference_subset import extract, MD5
        with args.spice.open('rb') as stream:
            if hashlib.file_digest(stream, 'md5').hexdigest() != MD5:
                raise ValueError('SPICE checksum mismatch')
        with h5py.File(args.spice, 'r') as source:
            for record in inputs[1]['records']:
                expected = {k: v for k, v in record.items() if k != 'pyscf'}
                if extract(source[record['source_group']], record['conformer_index']) != expected:
                    raise ValueError('Source HDF5 extraction changed')
        result['exact_hdf5_reextraction'] = True
    result['input_sha256'] = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                              for k, p in zip(('retained', 'candidate', 'provenance'), paths)}
    atomic_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    import sys
    if '--historical-level3' not in sys.argv:
        from report_spice_production_replay import main
    main()
