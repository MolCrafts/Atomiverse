#!/usr/bin/env python3
"""Validate completed settings evidence and attach independent baseline replay.

Pure validation/analysis only; imports no external engine and runs no solves.
Measured differences and unsupported lane bounds remain distinct.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pin_spice_reference_settings import PANELS, summarize
from qualify_spice_reference_subset import QUANTITIES, difference, qualify
from spice_historical_controls import content_hash, sha256, shell_keys
from spice_reference_sensitivity import paired_response
from spice_production import atomic_json


def validate_pair(entry, pin, geometries):
    """Reject partial, nonfinite, reshaped or relabelled paired SCF evidence."""
    if entry['status'] != 'converged' or set(entry['geometries']) != {'rounded', 'recovered'}:
        raise ValueError('Incomplete paired settings solve')
    for label, row in entry['geometries'].items():
        if row['converged'] is not True or row['cycles'] <= 0:
            raise ValueError('Unconverged settings solve')
        if row['geometry_sha256'] != content_hash(geometries[label]):
            raise ValueError('Changed solve geometry')
        if (row['nao'], row['nelectron']) != (pin['pyscf']['nao'], pin['pyscf']['nelectron']):
            raise ValueError('Changed SCF orbital identity')
        for q, (source, key, _) in QUANTITIES.items():
            # Checks shape and finite values without using the residual as a gate.
            difference(row[key], pin['spice'][source]['value'])
        if not np.isfinite([row['scf_energy'], row['dispersion_energy']]).all():
            raise ValueError('Nonfinite energy component')
        if abs(row['total_energy']-row['scf_energy']-row['dispersion_energy']) > 1e-10:
            raise ValueError('Inconsistent additive dispersion energy')
    response = paired_response(entry['geometries']['rounded'], entry['geometries']['recovered'])
    if response != entry['geometry_response']:
        raise ValueError('Changed signed geometry response')


def validate_study(study, pins, provenance, qualification):
    keys = lambda rows: [(r['source_group'],r['conformer_index']) for r in rows]
    if len(study['records']) != 14 or keys(study['records']) != keys(pins['records']):
        raise ValueError('Incomplete or reordered settings study')
    if study['panels'] != PANELS:
        raise ValueError('Changed executed panel controls')
    if study['spice_acceptance'] != 'pending' or study['spice_acceptance_bounds'] is not None:
        raise ValueError('Unsupported SPICE certification')
    for row,pin,archive,qual in zip(study['records'],pins['records'],provenance['records'],qualification['records']):
        if row['original_record_sha256'] != content_hash(pin):
            raise ValueError('Changed original SPICE record')
        if set(row['panels']) != set(PANELS):
            raise ValueError('Missing executed panel')
        bases=row['auxiliary_bases']
        if set(bases) != {'universal','etb-3','etb-sqrt3'}:
            raise ValueError('Missing nested auxiliary basis')
        previous=None
        for name in ('universal','etb-3','etb-sqrt3'):
            current=bases[name]['basis']
            if content_hash(current) != bases[name]['basis_sha256']:
                raise ValueError('Changed auxiliary basis contents')
            if previous and any(not shell_keys(previous[s]) < shell_keys(current[s]) for s in previous):
                raise ValueError('Auxiliary alias or lost shell')
            previous=current
        geometries=dict(rounded=pin['spice']['conformations']['value'],
                        recovered=np.asarray(archive['matches'][0]['molecule']['geometry']).reshape(-1,3).tolist())
        for name,entry in row['panels'].items():
            validate_pair(entry,pin,geometries)
            setting=PANELS[name]
            for solve in entry['geometries'].values():
                if setting['auxiliary'] is not None:
                    for kernel in ('full','erf_0.3'):
                        metric=solve['metrics'][kernel]
                        if (metric['absolute_eigenvalue_cutoff'] != setting['lindep'] or
                                metric['historical_fitting_condition_equivalence'] != 'pending' or
                                metric['dimension'] != bases[setting['auxiliary']]['nao']):
                            raise ValueError('Inconsistent metric/cutoff evidence')
        if row['analysis'] != summarize(row['panels'],qual['output_rounding_half_widths']):
            raise ValueError('Changed uncertainty analysis')
        for label in geometries:
            dual=row['independent_dispersion'][label]
            de=difference(dual['pyscf']['energy_hartree'],dual['original_program']['energy_hartree'])
            dg=difference(dual['pyscf']['gradient_hartree_per_bohr'],dual['original_program']['gradient_hartree_per_bohr'])
            if de>1e-8 or dg>1e-7:
                raise ValueError('Independent dispersion gate failed')


def main():
    root=Path(__file__).parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--pins',type=Path,default=root/'pins/spice_reference_subset.json')
    parser.add_argument('--provenance',type=Path,default=root/'pins/spice_reference_provenance.json')
    parser.add_argument('--sensitivity',type=Path,default=root/'pins/spice_reference_sensitivity.json')
    parser.add_argument('--source-root',type=Path,default=Path('/root/data/dft-loop/oracle-src'))
    args=parser.parse_args()
    study,pins,provenance,candidate=(json.loads(p.read_text()) for p in (args.input,args.pins,args.provenance,args.candidate))
    for key,path in dict(pins=args.pins,provenance=args.provenance,retained_sensitivity=args.sensitivity,
                         generator=root/'pin_spice_reference_settings.py',controls=root/'spice_historical_controls.py').items():
        if study['input_sha256'][key] != sha256(path):
            raise ValueError(f'Changed study input/source: {key}')
    qualification=qualify(pins,candidate,provenance)
    validate_study(study,pins,provenance,qualification)
    study['baseline_replay']=dict(candidate_sha256=sha256(args.candidate),
        pyscf_max_absolute_difference=qualification['pyscf_replay_max_absolute_difference'],
        limits=qualification['pyscf_reproducibility_limits'], records=14)
    study['historical_libxc_source_sha256']={}
    for version in ('5.1.5','6.2.2'):
        source=args.source_root/f'libxc-{version}'
        names=['src/xc.h','src/hyb_mgga_xc_wb97mv.c','src/maple2c/mgga_exc/hyb_mgga_xc_wb97mv.c','COPYING']
        study['historical_libxc_source_sha256'][version]={name:sha256(source/name) for name in names}
        study['historical_libxc_source_sha256'][version]['archive']=sha256(args.source_root/f'libxc-{version}.tar.gz')
    grid_path=root/'pins/spice_historical_grid.json'
    grid=json.loads(grid_path.read_text())
    if (grid['pins_sha256'] != sha256(args.pins) or
            grid['generator_sha256'] != sha256(root/'pin_spice_historical_grid.py') or
            grid['controls_sha256'] != sha256(root/'spice_historical_controls.py') or
            grid['molecule_builder_sha256'] != sha256(root/'pin_spice_reference_settings.py') or
            [(r['source_group'],r['conformer_index']) for r in grid['records']] !=
            [(r['source_group'],r['conformer_index']) for r in pins['records']]):
        raise ValueError('Changed historical-grid audit')
    study['historical_grid_audit']=dict(artifact_sha256=sha256(grid_path),
        maximum_partition_weight_difference=max(p['historical_vs_energy_weight_max_abs']
            for r in grid['records'] for p in r['parents']),
        maximum_moving_weight_fd_difference=max(float(np.max(p['finite_differences'][1]['component_max_abs']))
            for r in grid['records'] for p in r['parents']), remainder_bound=None)
    # Source inspection distinguishes the actual historical fitting algorithms
    # from the independent stock-PySCF controls. No inferred equality or bound.
    df_sources=['libfock/DiskDFJK.cc','libfock/MemDFJK.cc','lib3index/dfhelper.cc',
                'lib3index/fittingmetric.cc','libmints/matrix.cc']
    study['historical_df_source_audit']=dict(
        source_project='Psi4 v1.4.1/v1.8.1',license='LGPL-3.0',
        source_sha256={version:{name:sha256(args.source_root/f'psi4-v{version}/psi4/src/psi4'/name)
                              for name in df_sources} for version in ('1.4.1','1.8.1')},
        metric_rule='Matrix::power uses abs(lambda) < condition * max(abs(lambda)); relative cutoff',
        retained_driver='MemDFJK in all fourteen stdout records',
        long_range_rule='MemDFJK delegates to DFHelper::prepare_AO_wK_core/compute_wK: Coulomb metric inverse/full three-center factor and erf three-center factor; MemDFJK Hermitian symmetrization. DiskDFJK has the same factor pairing.',
        stock_pyscf_rule='range_coulomb builds erf metric and erf three-center factors with an absolute fallback cutoff',
        algorithm_equivalence='not established; distinct fitting approximations',
        historical_model_bound=None)
    study['analysis_sha256']=sha256(__file__)
    maximum={}
    for name in study['records'][0]['analysis']['comparisons']:
        maximum[name]={q:max(difference(0.*np.asarray(row['analysis']['comparisons'][name]['signed_changes'][g][q]),
                                     row['analysis']['comparisons'][name]['signed_changes'][g][q])
                             for row in study['records'] for g in ('rounded','recovered')) for q in QUANTITIES}
    study['maximum_absolute_measured_changes']=maximum
    atomic_json(args.output, study)
    print(json.dumps(dict(records=14,converged_solves=14*len(PANELS)*2,
                         baseline_replay=study['baseline_replay'],spice_acceptance='pending'),indent=2))


if __name__ == '__main__':
    main()
