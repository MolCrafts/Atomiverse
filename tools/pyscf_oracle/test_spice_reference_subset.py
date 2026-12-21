"""Scoped offline extractor tests. No PySCF import, network, or SCF solves."""
import json
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from qualify_spice_reference_subset import qualify, difference
from recover_spice_reference_provenance import matches, output_rounding_half_width
from pin_spice_reference_subset import extract, mapped_charge, raw_quadrupole


class SpiceReferenceSubset(unittest.TestCase):
    def test_mapped_formal_charges(self):
        self.assertEqual(mapped_charge('[NH3+:12][C@@H:2]([O-:3])[Cl:4]'), 0)
        self.assertEqual(mapped_charge('[Ca+2:12].[Cl-:1]'), 1)
        self.assertEqual(mapped_charge('[Fe++:3]'), 2)
        self.assertEqual(mapped_charge('[O:1]=[N:3][I:2]'), 0)

    def test_extract_preserves_order_precision_and_gradient_sign(self):
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory) / 'source.h5', 'w') as source:
                group = source.create_group('molecule')
                group['atomic_numbers'] = np.array([8, 1, 1], dtype='int16')
                group['smiles'] = [b'[O:1]([H:2])[H:3]']
                group['subset'] = [b'synthetic test']
                values = {
                    'conformations': (np.arange(18, dtype='float32').reshape(2, 3, 3) / 7, 'bohr'),
                    'dft_total_energy': (np.array([-76., -75.], dtype='float64'), 'hartree'),
                    'dft_total_gradient': (np.arange(18, dtype='float32').reshape(2, 3, 3) / 11, 'hartree/bohr'),
                    'scf_dipole': (np.arange(6, dtype='float32').reshape(2, 3), 'elementary_charge*bohr'),
                    'scf_quadrupole': (np.arange(18, dtype='float32').reshape(2, 3, 3), 'elementary_charge*bohr^2'),
                }
                for name, (value, unit) in values.items():
                    group[name] = value
                    group[name].attrs['units'] = unit
                record = extract(group, 1)
                self.assertEqual(record['atomic_numbers'], [8, 1, 1])
                for name, (value, unit) in values.items():
                    saved = record['spice'][name]
                    self.assertEqual(saved['dtype'], str(value.dtype))
                    self.assertEqual(saved['units'], unit)
                    np.testing.assert_array_equal(saved['value'], value[1])
                with self.assertRaises(ValueError):
                    extract(group, -1)
                group['scf_quadrupole'].attrs['units'] = 'debye*angstrom'
                with self.assertRaisesRegex(ValueError, 'unexpected units'):
                    extract(group, 0)

    def test_raw_quadrupole_spin_translation_and_effective_charges(self):
        # Independent point-electron moments: charged, dipolar, unequal spins.
        # I contributes its effective charge 25, not its atomic number 53.
        charges = np.array([25., 1.])
        nuclei = np.array([[.2, -.3, .4], [1.1, .7, -.2]])
        electrons = np.array([[.8, -.1, .5], [-.4, .6, -.7]])
        density = np.array([np.diag([13., 0.]), np.diag([0., 12.])])
        weights = np.array([13., 12.])
        # Diagonal AO position products, constructed independently of helper.
        rr = np.zeros((3, 3, 2, 2))
        for k, point in enumerate(electrons):
            rr[:, :, k, k] = np.outer(point, point)
        raw = raw_quadrupole(charges, nuclei, rr, density)
        expected = sum(q * np.outer(r, r) for q, r in zip(charges, nuclei))
        expected -= sum(w * np.outer(r, r) for w, r in zip(weights, electrons))
        np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(raw, raw_quadrupole(charges, nuclei, rr, density.sum(axis=0)))
        dipole = charges @ nuclei - weights @ electrons
        charge = charges.sum() - weights.sum()
        shift = np.array([.37, -.61, .23])
        shifted_rr = np.zeros_like(rr)
        for k, point in enumerate(electrons + shift):
            shifted_rr[:, :, k, k] = np.outer(point, point)
        translated = raw_quadrupole(charges, nuclei + shift, shifted_rr, density)
        np.testing.assert_allclose(charges @ (nuclei + shift) - weights @ (electrons + shift),
                                   dipole + charge * shift, rtol=0, atol=1e-13)
        np.testing.assert_allclose(translated, raw + np.outer(shift, dipole)
                                   + np.outer(dipole, shift) + charge * np.outer(shift, shift),
                                   rtol=0, atol=1e-13)
        self.assertGreater(abs(raw.trace()), 1.)

    def test_provenance_matches_export_precision_not_entry_index(self):
        geometry = np.array([[.123456789, -.4, .7]])
        record = {'spice': {'conformations': {'value': geometry.astype('float32').tolist()},
                            'dft_total_energy': {'value': -75.123456789}}}
        self.assertTrue(matches(record, geometry, -75.123456789))
        self.assertFalse(matches(record, geometry + .001, -75.123456789))
        self.assertFalse(matches(record, geometry, np.nextafter(-75.123456789, 0.)))

    def test_output_rounding_bounds_are_half_ulp(self):
        # At powers of two the spacing is asymmetric; use the larger side.
        values = np.array([1., -1., 0.], dtype='float32')
        bounds = output_rounding_half_width(values, 'float32')
        np.testing.assert_array_equal(bounds[:2], [2. ** -24, 2. ** -24])
        self.assertEqual(bounds[2], 2. ** -150)
        self.assertEqual(float(output_rounding_half_width(1., 'float64')), 2. ** -53)

    def test_independent_uks_control_translation(self):
        controls = json.loads((Path(__file__).parent / 'pins/spice_moment_controls.json').read_text())
        shift = np.asarray(controls['translation_bohr'])
        for record in controls['records']:
            original, translated = record['original'], record['translated']
            self.assertTrue(original['converged'])
            self.assertTrue(translated['converged'])
            mu = np.asarray(original['dipole'])
            expected_q = (original['quadrupole_raw'] + np.outer(shift, mu)
                          + np.outer(mu, shift) + record['charge'] * np.outer(shift, shift))
            np.testing.assert_allclose(translated['dipole'], mu + record['charge'] * shift,
                                       rtol=0, atol=record['limits']['dipole'])
            np.testing.assert_allclose(translated['quadrupole_raw'], expected_q,
                                       rtol=0, atol=record['limits']['quadrupole_raw'])
            np.testing.assert_allclose(translated['gradient'], original['gradient'],
                                       rtol=0, atol=record['limits']['gradient'])
            self.assertLess(abs(translated['total_energy'] - original['total_energy']),
                            record['limits']['energy'])
            if record['spin']:
                self.assertNotEqual(*original['nalpha_nbeta'])
        self.assertTrue(controls['unqualified_attempts'])
        self.assertEqual(controls['unqualified_attempts'][0]['status'], 'failed')

    def test_qualification_rejects_changed_source_provenance_and_scf(self):
        root = Path(__file__).parent / 'pins'
        retained = json.loads((root / 'spice_reference_subset.json').read_text())
        archive = json.loads((root / 'spice_reference_provenance.json').read_text())
        result = qualify(retained, retained, archive)
        self.assertEqual(result['spice_acceptance'], 'pending')
        self.assertIsNone(result['spice_acceptance_bounds'])
        self.assertEqual(result['pyscf_replay_max_absolute_difference']['energy'], 0)
        for change in ('source', 'scf', 'order'):
            candidate = copy.deepcopy(retained)
            if change == 'source':
                candidate['records'][0]['spice']['scf_dipole']['value'][0] += .01
            elif change == 'scf':
                candidate['records'][0]['pyscf']['total_energy'] += .01
            else:
                candidate['records'].reverse()
            with self.assertRaises(ValueError):
                qualify(retained, candidate, archive)
        for change in ('geometry', 'energy', 'digest', 'ambiguity'):
            changed_archive = copy.deepcopy(archive)
            match = changed_archive['records'][0]['matches'][0]
            if change == 'geometry':
                match['molecule']['geometry'][0] += .01
            elif change == 'energy':
                match['stdout'] = match['stdout'].replace('Total Energy =', 'Removed Energy =')
                match['stdout_sha256'] = hashlib.sha256(match['stdout'].encode()).hexdigest()
            elif change == 'digest':
                match['stdout'] += 'corrupted'
            else:
                changed_archive['records'][0]['matches'].append(copy.deepcopy(match))
            with self.assertRaises(ValueError):
                qualify(retained, retained, changed_archive)
        for left, right in (([0], [float('nan')]), ([0], [[0]])):
            with self.assertRaises(ValueError):
                difference(left, right)

    def test_recovered_numerical_settings_and_separate_rounding_lanes(self):
        root = Path(__file__).parent / 'pins'
        pins = json.loads((root / 'spice_reference_subset.json').read_text())
        archive = json.loads((root / 'spice_reference_provenance.json').read_text())
        result = qualify(pins, pins, archive)
        self.assertEqual(len(result['records']), 14)
        versions = set()
        for row, record in zip(result['records'], pins['records']):
            settings = row['recovered_settings']
            self.assertEqual(settings['auxiliary_basis'], 'DEF2-UNIVERSAL-JKFIT')
            self.assertEqual(settings['schwarz_cutoff'], 1e-12)
            self.assertEqual(settings['fitting_condition'], 1e-10)
            self.assertEqual(settings['weights_tolerance'], 1e-15)
            versions.add(settings['libxc_version'])
            for quantity, source in (('energy', 'dft_total_energy'),
                                     ('gradient', 'dft_total_gradient'),
                                     ('dipole', 'scf_dipole'),
                                     ('raw_quadrupole', 'scf_quadrupole')):
                field = record['spice'][source]
                np.testing.assert_array_equal(row['output_rounding_half_widths'][quantity],
                    output_rounding_half_width(field['value'], field['dtype']))
            if 53 in record['atomic_numbers']:
                self.assertEqual(settings['ecp_gradient'], 'numerical in retained Psi4 stdout')
        changed = copy.deepcopy(archive)
        match = changed['records'][0]['matches'][0]
        match['stdout'] = match['stdout'].replace('DEF2-UNIVERSAL-JKFIT', 'DIFFERENT-JKFIT', 1)
        match['stdout_sha256'] = hashlib.sha256(match['stdout'].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'inconsistent retained setting'):
            qualify(pins, pins, changed)
        self.assertEqual(versions, {'5.1.5', '6.2.2'})
        self.assertIsNone(result['spice_acceptance_bounds'])

    def test_checked_in_fixture_physical_conventions(self):
        root = Path(__file__).parent
        fixture = json.loads((root / 'pins/spice_reference_subset.json').read_text())
        self.assertEqual(len(fixture['records']), 14)
        covered = set()
        for record in fixture['records']:
            covered.update(record['atomic_numbers'])
            self.assertEqual(mapped_charge(record['mapped_smiles']), 0)
            pin = record['pyscf']
            self.assertTrue(pin['converged'])
            self.assertAlmostEqual(pin['total_energy'], pin['scf_energy'] + pin['dispersion_energy'], places=12)
            np.testing.assert_array_equal(pin['forces'], -np.asarray(pin['gradient']))
            raw = np.asarray(pin['scf_quadrupole_raw'])
            np.testing.assert_allclose(raw, raw.T, rtol=0, atol=1e-10)
            np.testing.assert_allclose(pin['scf_quadrupole_traceless_diagnostic'],
                                       (3 * raw - np.eye(3) * raw.trace()) / 2,
                                       rtol=0, atol=1e-10)
            self.assertGreater(abs(raw.trace()), 1e-3)
            self.assertEqual(np.asarray(pin['gradient']).shape, (len(record['atomic_numbers']), 3))
            if 53 in record['atomic_numbers']:
                self.assertEqual(sum(record['atomic_numbers']) - pin['nelectron'], 28)
                self.assertEqual(pin['ecp_map'], {'I': 'def2-tzvppd'})
            else:
                self.assertEqual(pin['ecp_map'], {})
        self.assertEqual(covered, {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})


if __name__ == '__main__':
    unittest.main()
