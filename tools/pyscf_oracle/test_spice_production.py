"""Named pure-helper units; no PySCF imports, solves or external input files."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from spice_historical_controls import content_hash
from spice_production import (ANGSTROM_IN_BOHR, HARTREE_IN_EV, LIMITS, MOMENTS,
    UNITS, atomic_json, component_report, normalize_native, production_report, validate_replay)


def panel():
    manifest = dict(schema_version=1, kind='spice_production_manifest', units=UNITS,
        moments=MOMENTS, native_limits=LIMITS, settings=dict(scf=dict(max_cycle=200)),
        sources=dict(pyscf_version='synthetic-fixture'), records=[])
    replay = dict(kind='spice_production_replay', status='complete', units=UNITS,
                  moments=MOMENTS, sources=manifest['sources'], records=[])
    native = dict(kind='spice_native_results', backend='cpu', status='complete',
                  units=UNITS, moments=MOMENTS, records=[])
    q = [[2., .5, -.25], [.5, 3., .75], [-.25, .75, 4.]]
    gradient = [[.1, -.2, .3], [-.1, .2, -.3]]
    for i in range(14):
        identity = dict(source_group=f'/synthetic-{i}', conformer_index=0)
        source = dict(identity, atomic_numbers=[1, 1], charge=0, spin=0, spice={
            'conformations':dict(value=[[0., 0., 0.], [1., 0., 0.]], units='bohr'),
            'dft_total_energy':dict(value=-1., units=UNITS['energy']),
            'dft_total_gradient':dict(value=gradient, units=UNITS['force']),
            'scf_dipole':dict(value=[1., 2., 3.], units=UNITS['dipole']),
            'scf_quadrupole':dict(value=q, units=UNITS['raw_quadrupole'])})
        frozen = dict(identity, source=source, source_sha256=content_hash(source),
                      solver_identity=dict(nao=2, nelectron=2), grid=dict(retained=42), metrics={
                          'full':dict(method='CD', dimension=2, actual_cderi_rows=2),
                          'erf_0.3':dict(method='eig-fallback', dimension=2, actual_cderi_rows=1)})
        manifest['records'].append(frozen)
        replay['records'].append(dict(identity, source_sha256=frozen['source_sha256'],
            geometry_sha256=content_hash(source['spice']['conformations']['value']),
            solver_identity=frozen['solver_identity'], grid=frozen['grid'], converged=True,
            cycles=8, scf_energy=-.9, dispersion_energy=-.1, total_energy=-1.,
            scf_gradient=gradient, gradient=gradient, scf_dipole=[1., 2., 3.], scf_quadrupole_raw=q,
            metrics={k:dict(v, minimum_eigenvalue=0., maximum_eigenvalue=1.)
                     for k,v in frozen['metrics'].items()}, independent_dispersion=dict(
                pyscf=dict(energy_hartree=-.1, gradient_hartree_per_bohr=[[0.]*3]*2),
                original_program=dict(energy_hartree=-.1, gradient_hartree_per_bohr=[[0.]*3]*2))))
        native['records'].append(dict(identity, atomic_numbers=[1, 1], charge=0, spin=0,
            converged=True, geometry=source['spice']['conformations']['value'], total_energy=-1.,
            forces=[[-.1, .2, -.3], [.1, -.2, .3]], scf_dipole=[1., 2., 3.], scf_quadrupole_raw=q))
    for doc in (replay, native):
        doc['manifest_sha256'] = content_hash(manifest)
        doc['settings_sha256'] = content_hash(manifest['settings'])
    return manifest, replay, native


class SpiceProduction(unittest.TestCase):
    def test_force_sign_and_hdf5_residual_is_not_a_gate(self):
        manifest, replay, native = panel()
        frozen = manifest['records'][0]
        frozen['source']['spice']['dft_total_energy']['value'] = -2.
        frozen['source_sha256'] = content_hash(frozen['source'])
        replay['records'][0]['source_sha256'] = frozen['source_sha256']
        for doc in (replay, native):
            doc['manifest_sha256'] = content_hash(manifest)
        report = production_report(replay, manifest, native=native)
        self.assertEqual(report['native_acceptance'], 'passed')
        self.assertFalse(report['hdf5_residuals_are_gates'])
        self.assertEqual(report['records'][0]['native_minus_hdf5']['energy']['signed'], 1.)
        native['records'][0]['forces'][0][0] = .1
        report = production_report(replay, manifest, native=native)
        self.assertEqual(report['native_acceptance'], 'failed')
        self.assertEqual(report['records'][0]['native_minus_pyscf']['force']['signed'][0][0], .2)

    def test_inclusive_thresholds_and_each_component_above_boundary(self):
        zeros = dict(energy=0., force=np.zeros((2, 3)), dipole=np.zeros(3), raw_quadrupole=np.zeros((3, 3)))
        for quantity, limit in LIMITS.items():
            for sign in (-1., 1.):
                for magnitude, accepted in ((limit, True), (np.nextafter(limit, np.inf), False)):
                    values = {k: np.array(v, copy=True) for k,v in zeros.items()}
                    values[quantity].flat[-1] = sign*magnitude
                    result = component_report(values, zeros, LIMITS)
                    self.assertEqual(result[quantity]['passed'], accepted)
                    self.assertEqual(np.asarray(result[quantity]['signed']).flat[-1], sign*magnitude)
                    self.assertTrue(all(v['passed'] for k,v in result.items() if k != quantity))

    def test_public_units_preserve_raw_trace_and_force_direction(self):
        manifest, _, native = panel()
        row = copy.deepcopy(native['records'][0])
        row['geometry'] = (np.asarray(row['geometry'])/ANGSTROM_IN_BOHR).tolist()
        row['total_energy'] *= HARTREE_IN_EV
        row['forces'] = (np.asarray(row['forces'])*HARTREE_IN_EV*ANGSTROM_IN_BOHR).tolist()
        row['scf_dipole'] = (np.asarray(row['scf_dipole'])/ANGSTROM_IN_BOHR).tolist()
        row['scf_quadrupole_raw'] = (np.asarray(row['scf_quadrupole_raw'])/ANGSTROM_IN_BOHR**2).tolist()
        units = dict(geometry='angstrom', energy='eV', force='eV/angstrom',
            dipole='elementary_charge*angstrom', raw_quadrupole='elementary_charge*angstrom^2')
        values = normalize_native(row, units, MOMENTS, manifest['records'][0])
        self.assertAlmostEqual(float(values['energy']), -1.)
        np.testing.assert_allclose(values['force'], [[-.1, .2, -.3], [.1, -.2, .3]], atol=1e-15, rtol=0)
        self.assertAlmostEqual(float(values['raw_quadrupole'].trace()), 9.)
        np.testing.assert_allclose(values['dipole'], [1., 2., 3.], atol=1e-15, rtol=0)

    def test_missing_native_and_missing_replay_are_incomplete(self):
        manifest, replay, _ = panel()
        result = production_report(replay, manifest)
        self.assertEqual(result['native_acceptance'], 'incomplete')
        self.assertEqual(result['oracle_replay'], 'incomplete')
        self.assertNotIn('native_minus_pyscf', result['records'][0])
        self.assertEqual(production_report(replay, manifest, replay=copy.deepcopy(replay))['oracle_replay'], 'passed')

    def test_replay_rejects_identity_order_geometry_settings_and_partial_data(self):
        manifest, replay, _ = panel()
        validate_replay(replay, manifest)
        for kind in ('missing', 'extra', 'duplicate', 'order', 'geometry', 'settings',
                     'sources', 'basis', 'grid', 'unconverged', 'cycle', 'partial', 'units', 'origin'):
            changed = copy.deepcopy(replay)
            row = changed['records'][0]
            if kind == 'missing': changed['records'].pop()
            elif kind == 'extra': changed['records'].append(copy.deepcopy(row))
            elif kind == 'duplicate': changed['records'][1] = copy.deepcopy(row)
            elif kind == 'order': changed['records'].reverse()
            elif kind == 'geometry': row['geometry_sha256'] = 'changed'
            elif kind == 'settings': changed['settings_sha256'] = 'changed'
            elif kind == 'sources': changed['sources'] = {}
            elif kind == 'basis': row['solver_identity']['nao'] = 3
            elif kind == 'grid': row['grid']['retained'] += 1
            elif kind == 'unconverged': row['converged'] = False
            elif kind == 'cycle': row['cycles'] = 201
            elif kind == 'partial': changed['status'] = 'incomplete'
            elif kind == 'units': changed['units']['force'] = 'eV/angstrom'
            else: changed['moments']['origin_bohr'] = [1., 0., 0.]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_replay(changed, manifest)

    def test_replay_rejects_shapes_nonfinite_and_double_dispersion(self):
        manifest, replay, _ = panel()
        for key,value in [('gradient', [0., 0., 0.]), ('scf_quadrupole_raw', [0.]*6),
                          ('scf_dipole', [float('nan'), 2., 3.]), ('total_energy', float('inf')),
                          ('scf_energy', -1.), ('scf_gradient', [[0.]*3]*2)]:
            changed = copy.deepcopy(replay)
            changed['records'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_replay(changed, manifest)
        changed = copy.deepcopy(replay)
        changed['records'][0]['independent_dispersion']['original_program']['gradient_hartree_per_bohr'][0][1] = 2e-7
        with self.assertRaises(ValueError):
            validate_replay(changed, manifest)

    def test_metric_method_rank_and_finite_eigenvalue_observations(self):
        manifest, replay, _ = panel()
        for key,value in [('method', 'CD'), ('actual_cderi_rows', 2),
                          ('minimum_eigenvalue', float('nan'))]:
            changed = copy.deepcopy(replay)
            changed['records'][0]['metrics']['erf_0.3'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_replay(changed, manifest)

    def test_native_rejects_geometry_units_moments_shape_and_nonconvergence(self):
        manifest, replay, native = panel()
        for kind in ('identity', 'order', 'partial', 'settings', 'geometry', 'species', 'charge',
                     'spin', 'unconverged', 'units', 'origin', 'traceless', 'shape', 'finite'):
            changed = copy.deepcopy(native)
            row = changed['records'][0]
            if kind == 'identity': row['source_group'] = '/other'
            elif kind == 'order': changed['records'].reverse()
            elif kind == 'partial': changed['status'] = 'incomplete'
            elif kind == 'settings': changed['settings_sha256'] = 'changed'
            elif kind == 'geometry': row['geometry'][0][0] += 1e-5
            elif kind == 'species': row['atomic_numbers'][0] = 2
            elif kind == 'charge': row['charge'] = 1
            elif kind == 'spin': row['spin'] = 2
            elif kind == 'unconverged': row['converged'] = False
            elif kind == 'units': changed['units']['force'] = 'unknown'
            elif kind == 'origin': changed['moments']['origin_bohr'] = [1., 0., 0.]
            elif kind == 'traceless': changed['moments']['quadrupole'] = 'half traceless'
            elif kind == 'shape': row['scf_quadrupole_raw'] = [0.]*6
            else: row['forces'][0][1] = float('nan')
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                production_report(replay, manifest, native=changed)

    def test_atomic_serialization_preserves_complete_file_on_nonfinite_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'pins.json'
            atomic_json(path, dict(status='complete', records=14))
            with self.assertRaises(ValueError):
                atomic_json(path, dict(status='incomplete', value=float('nan')))
            self.assertEqual(json.loads(path.read_text()), dict(status='complete', records=14))
            self.assertFalse(path.with_suffix('.json.writing').exists())


if __name__ == '__main__':
    unittest.main()
