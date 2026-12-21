#!/usr/bin/env python3
"""Add finite componentwise sensitivity comparisons; never certify SPICE bounds."""
import argparse
import json
from pathlib import Path

from spice_reference_sensitivity import (paired_response, component_difference,
                                         convergence_envelope, QUANTITIES, difference)
from spice_historical_controls import sha256
from spice_production import atomic_json


def summarize_panels(panels):
    """Componentwise finite differences on both geometries, without SPICE values.

    Missing/nonconverged panels remain explicit; no last-step extrapolation or
    observed residual is promoted to an uncertainty bound.
    """
    pairs = {
        'scf': ('baseline', 'tight'),
        'grid_75_99': ('unpruned-75-302', 'unpruned-99-590'),
        'grid_99_150': ('unpruned-99-590', 'unpruned-150-974'),
        'pruned_unpruned': ('tight', 'unpruned-75-302'),
        'df': ('unpruned-99-590', 'df-universal'),
        'auxiliary_basis_alias_control': ('df-universal', 'df-refined'),
    }
    report = {'auxiliary_refinement': {
        'status': 'pending',
        'reason': 'Installed def2-qzvpp-jkfit and def2-universal-jkfit are identical for this panel; an alias is not a refinement.'}}
    for name, (left, right) in pairs.items():
        if any(p not in panels or panels[p]['status'] != 'converged' for p in (left, right)):
            report[name] = {'status': 'pending', 'required_panels': [left, right]}
            continue
        changes = {g: paired_response(panels[left]['geometries'][g],
                                      panels[right]['geometries'][g])
                   for g in ('rounded', 'recovered')}
        stability = {q: component_difference(panels[left]['geometry_response'][q],
                                             panels[right]['geometry_response'][q])
                     for q in QUANTITIES}
        report[name] = dict(status='measured', observable_changes=changes,
                            geometry_response_change=stability,
                            finite_sample_envelope=convergence_envelope(list(changes.values())))
    return report


def validate_panel_completion(requested, panels):
    """Reject interrupted evidence even if the final record identity exists."""
    if not requested or set(requested) != set(panels):
        raise ValueError('Incomplete sensitivity panel evidence')
    for entry in panels.values():
        if entry['status'] == 'converged':
            if set(entry['geometries']) != {'rounded', 'recovered'}:
                raise ValueError('Incomplete paired geometry evidence')
        elif entry['status'] != 'nonconverged' or not entry.get('error'):
            raise ValueError('Nonterminal or unexplained sensitivity panel')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pins', type=Path, default=Path(__file__).parent / 'pins/spice_reference_subset.json')
    args = parser.parse_args()
    result = json.loads(args.input.read_text())
    generator = Path(__file__).with_name('spice_reference_sensitivity.py')
    if sha256(generator) != result['input_sha256']['generator']:
        raise ValueError('Sensitivity generator changed')
    pins = json.loads(args.pins.read_text())
    if sha256(args.pins) != result['input_sha256']['pins']:
        raise ValueError('Retained pins changed')
    keys = [(r['source_group'], r['conformer_index']) for r in result['records']]
    if keys != [(r['source_group'], r['conformer_index']) for r in pins['records']]:
        raise ValueError('Record identities or order changed')
    if len(keys) != 14 or len(set(keys)) != 14:
        raise ValueError('Expected all 14 distinct records')
    for row, pin in zip(result['records'], pins['records']):
        validate_panel_completion(result['panels'], row['panels'])
        baseline = row['panels'].get('baseline')
        if baseline and baseline['status'] == 'converged':
            replay = {q: difference(pin['pyscf'][key], baseline['geometries']['rounded'][key])
                      for q, (_, key, _) in QUANTITIES.items()}
            if any(replay[q] > limit for q, (_, _, limit) in QUANTITIES.items()):
                raise ValueError('Baseline PySCF reproducibility failed')
            row['baseline_replay_max_absolute_difference'] = replay
        row['sensitivity_comparisons'] = summarize_panels(row['panels'])
    missing = 'actual auxiliary-basis refinement (the named QZVPP comparison is an alias)'
    if missing not in result['pending_evidence']:
        result['pending_evidence'].append(missing)
    result['panel_semantics'] = {'df-refined': 'Named-basis alias control, not auxiliary refinement; see per-record pending evidence.'}
    result['analysis_sha256'] = sha256(__file__)
    atomic_json(args.output, result)


if __name__ == '__main__':
    main()
