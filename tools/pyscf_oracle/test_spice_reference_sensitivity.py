"""Pure componentwise sensitivity units: no external engine imports or solves."""
import copy
import unittest

import numpy as np

from spice_reference_sensitivity import (component_difference, convergence_envelope,
                                          paired_response)
from summarize_spice_reference_sensitivity import summarize_panels, validate_panel_completion


class SpiceReferenceSensitivity(unittest.TestCase):
    def test_component_response_preserves_sign_shape_and_small_lanes(self):
        left = [[1., 2., 3.], [4., 5., 6.]]
        right = [[1.125, 1.75, 3.], [4., 5.0625, 5.5]]
        self.assertEqual(component_difference(left, right),
                         [[.125, -.25, 0.], [0., .0625, -.5]])
        self.assertEqual(component_difference(1., 1.125), .125)
        for bad in ([[1., 2., 3.]], [[1., 2., float('nan')], [4., 5., 6.]],
                    [[1., 2., float('inf')], [4., 5., 6.]]):
            with self.assertRaises(ValueError):
                component_difference(left, bad)

    def test_envelope_is_componentwise_and_rejects_empty_or_changed_shapes(self):
        values = dict(energy=-.125, gradient=[[.5, -.25, .125]],
                      dipole=[.25, -.5, 0.], raw_quadrupole=np.eye(3).tolist())
        other = copy.deepcopy(values)
        other['gradient'] = [[-.25, .125, -.75]]
        result = convergence_envelope([values, other])
        self.assertEqual(result['gradient'], [[.5, .25, .75]])
        self.assertEqual(result['energy'], .125)
        with self.assertRaises(ValueError):
            convergence_envelope([])
        other['gradient'] = [0.]
        with self.assertRaises(ValueError):
            convergence_envelope([values, other])

    def test_completion_rejects_interrupted_last_record(self):
        requested = {'baseline': {}, 'tight': {}}
        panels = {'baseline': {'status': 'converged',
                              'geometries': {'rounded': {}, 'recovered': {}}}}
        with self.assertRaisesRegex(ValueError, 'Incomplete sensitivity'):
            validate_panel_completion(requested, panels)
        panels['tight'] = {'status': 'pending', 'geometries': {}}
        with self.assertRaisesRegex(ValueError, 'Nonterminal'):
            validate_panel_completion(requested, panels)
        panels['tight']['status'] = 'nonconverged'
        with self.assertRaisesRegex(ValueError, 'unexplained'):
            validate_panel_completion(requested, panels)
        panels['tight']['error'] = 'SCF not converged at fixed cycle limit'
        validate_panel_completion(requested, panels)
        panels['baseline']['geometries'].pop('recovered')
        with self.assertRaisesRegex(ValueError, 'Incomplete paired'):
            validate_panel_completion(requested, panels)
        with self.assertRaises(ValueError):
            validate_panel_completion({}, {})

    def test_panel_comparisons_keep_missing_and_nonconverged_explicit(self):
        def observable(x):
            return dict(total_energy=x, gradient=[[x, 0., -x]],
                        scf_dipole=[x, 0., 0.], scf_quadrupole_raw=(np.eye(3)*x).tolist())
        def panel(x, response):
            rounded, recovered = observable(x), observable(x+response)
            return dict(status='converged', geometries=dict(rounded=rounded, recovered=recovered),
                        geometry_response=paired_response(rounded, recovered))
        panels = dict(baseline=panel(1., .125), tight=panel(1.25, .1875))
        result = summarize_panels(panels)
        self.assertEqual(result['scf']['status'], 'measured')
        self.assertEqual(result['scf']['observable_changes']['rounded']['energy'], .25)
        self.assertEqual(result['scf']['geometry_response_change']['energy'], .0625)
        self.assertEqual(result['scf']['finite_sample_envelope']['energy'], .3125)
        self.assertEqual(result['df']['status'], 'pending')
        panels['tight']['status'] = 'nonconverged'
        self.assertEqual(summarize_panels(panels)['scf']['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
