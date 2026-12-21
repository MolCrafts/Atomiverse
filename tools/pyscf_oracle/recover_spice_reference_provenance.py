#!/usr/bin/env python3
"""Offline QCArchive recovery; tests import only the pure matching/rounding helpers.

Match original SPICE float32 geometry AND float64 energy, not conformer indices:
openmm/spice-dataset downloader/downloader.py groups complete records and may
filter high forces before exporting. Current archive ordering is not historical
HDF5 ordering. Requires qcportal, numpy; no PySCF or ATV calculation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def matches(record, geometry, energy):
    """Exact export-precision matching; no numerical acceptance tolerance."""
    return (np.array_equal(np.asarray(record['spice']['conformations']['value'], dtype=np.float32),
                           np.asarray(geometry, dtype=np.float32))
            and record['spice']['dft_total_energy']['value'] == energy)


def output_rounding_half_width(value, dtype):
    """Conservative nearest-rounding half ULP, never a geometry-response bound."""
    values = np.asarray(value, dtype=dtype)
    upper = np.nextafter(values, np.array(np.inf, dtype=dtype)).astype(np.float64)
    lower = np.nextafter(values, np.array(-np.inf, dtype=dtype)).astype(np.float64)
    exact = values.astype(np.float64)
    return np.maximum(upper - exact, exact - lower) / 2


def main():
    from qcportal import PortalClient
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads(args.pins.read_text())
    client = PortalClient('https://ml.qcarchive.molssi.org')
    result = {'endpoint': client.address, 'pins_sha256': hashlib.sha256(args.pins.read_bytes()).hexdigest(),
              'matching': 'exact float32 geometry and float64 total energy; all matches retained',
              'qualification': 'pending historical engine defaults and independent numerical bounds',
              'records': []}
    datasets = {}
    candidates = {}
    for source in pins['records']:
        subset = source['subset']
        if subset not in datasets:
            datasets[subset] = client.get_dataset('singlepoint', subset)
        dataset = datasets[subset]
        prefix = source['source_group'].lstrip('/') + '-'
        names = [name for name in dataset.entry_names if name.startswith(prefix)]
        specs = [name for name, spec in dataset.specifications.items()
                 if spec.specification.method == 'wb97m-d3bj']
        recovered = []
        key = (subset, prefix)
        if key not in candidates:
            candidates[key] = list(dataset.iterate_records(entry_names=names, specification_names=specs))
        for entry, spec, record in candidates[key]:
            if record is None or record.status != 'complete':
                continue
            props = record.properties
            energy = props.get('dft total energy', props.get('dft_total_energy'))
            if energy != source['spice']['dft_total_energy']['value']:
                continue
            molecule = record.molecule
            if not matches(source, molecule.geometry, energy):
                continue
            stdout = record.stdout or ''
            recovered.append({'entry_name': entry, 'specification_name': spec,
                              'record_id': record.id, 'molecule_id': record.molecule_id,
                              'specification': json.loads(record.specification.model_dump_json()),
                              'molecule': json.loads(molecule.model_dump_json()),
                              'geometry_rounding_displacement_bohr': (np.asarray(molecule.geometry)
                                  - np.asarray(source['spice']['conformations']['value'])).tolist(),
                              'compute_history': [json.loads(h.model_dump_json(exclude={'outputs_'})) for h in record.compute_history],
                              'stdout_sha256': hashlib.sha256(stdout.encode()).hexdigest(),
                              'stdout': stdout})
        result['records'].append({'source_group': source['source_group'],
                                  'conformer_index': source['conformer_index'],
                                  'dataset_id': dataset.id, 'matches': recovered,
                                  'output_rounding_half_widths': {name: output_rounding_half_width(
                                      field['value'], field['dtype']).tolist()
                                      for name, field in source['spice'].items()
                                      if name != 'conformations'}})
        args.output.with_suffix('.partial.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if any(not record['matches'] for record in result['records']):
        raise RuntimeError('Unmatched records; partial evidence retained, qualification pending')
    args.output.with_suffix('.partial.json').replace(args.output)


if __name__ == '__main__':
    main()
