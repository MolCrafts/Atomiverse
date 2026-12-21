"""Exact named pure-helper units. No PySCF import, solve, or network access."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from spice_historical_controls import (BS_RADII, filter_grid, historical_radial, historical_partition,
                                      metric_summary, nested_union, shell_keys, weight_mask, historical_ecp)
from pin_spice_reference_settings import summarize, validate_inputs
from spice_reference_sensitivity import paired_response
from summarize_spice_reference_settings import validate_pair


class SpiceReferenceSettings(unittest.TestCase):
    def test_historical_radial_integrates_known_moments(self):
        # Independent exact integrals of e^-r and r^2 e^-r on [0,infinity).
        for z in (1, 6, 35, 53):
            r, dr = historical_radial(2400, z)
            self.assertTrue(np.all(np.diff(r) > 0))
            self.assertTrue(np.all(dr > 0))
            self.assertAlmostEqual(float(np.sum(dr*np.exp(-r))), 1., delta=1e-9)
            self.assertAlmostEqual(float(np.sum(dr*r*r*np.exp(-r))), 2., delta=1e-9)
        self.assertEqual(BS_RADII[53], 2.646)
        for n,z in ((0,1), (75,54)):
            with self.assertRaises(ValueError):
                historical_radial(n,z)

    def test_historical_partition_size_permutation_and_translation(self):
        nuclei = np.array([[-1., 0., 0.], [1., 0., 0.]])
        points = np.array([[0., 0., 0.], [-1., .1, .2], [.4, -.2, .3]])
        np.testing.assert_array_equal(historical_partition([1,1], nuclei, points)[:,0], [.5,.5])
        result = historical_partition([1,53], nuclei, points)
        self.assertLess(result[0,0], .5)
        np.testing.assert_allclose(result.sum(axis=0), 1., rtol=0, atol=1e-15)
        np.testing.assert_allclose(historical_partition([53,1], nuclei[::-1], points)[::-1], result,
                                   rtol=0, atol=1e-15)
        shift = np.array([.125, -.25, .5])
        np.testing.assert_allclose(historical_partition([1,53], nuclei+shift, points+shift), result,
                                   rtol=0, atol=1e-15)
        with self.assertRaises(ValueError):
            historical_partition([1,54], nuclei, points)

    def test_nested_auxiliary_union_keeps_contractions_and_rejects_aliases(self):
        contracted = [0, [4., .2], [1., .8]]
        old = {'H': [contracted, [1,[.5,1.]]]}
        original = copy.deepcopy(old)
        generated = {'H': [[0,[1.,1.]], [2,[.7,1.]], [0,[1.,1.]]]}
        union = nested_union(old,generated)
        self.assertEqual(old,original)
        self.assertEqual(len(union['H']),4)
        self.assertTrue(shell_keys(old['H']) < shell_keys(union['H']))
        self.assertEqual(union['H'][0],contracted)
        for bad in (old, {'I': generated['H']}):
            with self.assertRaises(ValueError):
                nested_union(old,bad)

    def test_historical_ecp_parser_preserves_local_and_radial_channels(self):
        text = 'I 0\nI-ECP 1 28\np-ul potential\n1\n2 4.0D+00 -2.0D+00\ns-ul potential\n2\n0 1.5 3.0\n2 2.5 -1.0\n'
        ecp = historical_ecp(text,'I')
        self.assertEqual(ecp[0],28)
        self.assertEqual(ecp[1][0][0],-1)
        self.assertEqual(ecp[1][0][1][2],[[4.,-2.]])
        self.assertEqual(ecp[1][1][0],0)
        self.assertEqual(ecp[1][1][1][0],[[1.5,3.]])
        self.assertEqual(ecp[1][1][1][2],[[2.5,-1.]])
        with self.assertRaises(ValueError):
            historical_ecp(text,'Br')
        with self.assertRaises(ValueError):
            historical_ecp(text+text,'I')

    def test_metric_audit_distinguishes_rank_from_cholesky_and_relative_condition(self):
        eigenvalues = [1e-12, 1e-8, 1e-6, 1e6]
        cd = metric_summary(eigenvalues,1e-7,4,'CD')
        eig = metric_summary(eigenvalues,1e-7,2,'eig')
        self.assertEqual(cd['numerical_rank'],2)
        self.assertEqual(cd['actual_cderi_rows'],4)
        self.assertEqual(eig['actual_cderi_rows'],2)
        self.assertEqual(metric_summary(eigenvalues,1e-10,3,'eig')['numerical_rank'],3)
        self.assertEqual(cd['historical_fitting_condition_equivalence'],'pending')
        with self.assertRaises(ValueError):
            metric_summary(eigenvalues,1e-7,4,'eig')
        with self.assertRaises(ValueError):
            metric_summary([float('nan')],1e-7,1,'CD')

    def test_weight_mask_keeps_signed_lanes_and_strict_cutoff(self):
        weights = np.array([-2e-15,-1e-15,0.,1e-15,2e-15])
        np.testing.assert_array_equal(weight_mask(weights,1e-15), [True,False,False,False,True])
        np.testing.assert_array_equal(weight_mask(weights,0.), [True,True,False,True,True])
        coords = np.arange(15).reshape(5, 3)
        grids = SimpleNamespace(coords=coords, weights=weights, non0tab='stale mask')
        audit = filter_grid(grids, 1e-15)
        np.testing.assert_array_equal(grids.coords, coords[[0, 4]])
        np.testing.assert_array_equal(grids.weights, weights[[0, 4]])
        self.assertIsNone(grids.non0tab)
        self.assertEqual(audit, dict(before_weight_filter=5, retained=2, cutoff=1e-15,
                                    derivative_mask='same partitioned-weight mask'))
        for w,c in ((weights,-1.), ([float('nan')],0.), (weights,float('nan'))):
            with self.assertRaises(ValueError):
                weight_mask(w,c)

    def test_signed_interactions_cannot_be_promoted_to_bounds(self):
        def observable(x):
            return dict(total_energy=x, gradient=[[x,0.,-x]], scf_dipole=[x,0.,0.],
                        scf_quadrupole_raw=(np.eye(3)*x).tolist())
        def panel(x,response):
            geometries=dict(rounded=observable(x), recovered=observable(x+response))
            return dict(status='converged',geometries=geometries,
                        geometry_response=paired_response(**geometries))
        panels = {'historical-controls':panel(1.,.125), 'radial-150':panel(1.25,.25),
                  'angular-974':panel(1.5,.375), 'joint-150-974':panel(2.,.625)}
        rounding = dict(energy=1e-12, gradient=[[1e-9]*3], dipole=[1e-8]*3,
                        raw_quadrupole=[[1e-7]*3]*3)
        result=summarize(panels,rounding)
        self.assertEqual(result['comparisons']['radial']['signed_changes']['rounded']['energy'],.25)
        self.assertEqual(result['comparisons']['radial']['geometry_interaction']['energy'],.125)
        self.assertEqual(result['radial_angular_interaction']['signed_changes']['rounded']['energy'],.25)
        self.assertEqual(result['spice_acceptance'],'pending')
        self.assertIsNone(result['componentwise_uncertainty']['energy']['total_bound'])
        self.assertEqual(result['componentwise_uncertainty']['gradient']['total_bound'],[[None]*3])
        self.assertEqual(result['componentwise_uncertainty']['energy']['output_rounding']['bound'],1e-12)
        self.assertEqual(result['comparisons']['libxc_5_vs_7']['status'],'pending')
        panels['radial-150']['status']='pending'
        self.assertEqual(summarize(panels,rounding)['radial_angular_interaction']['status'],'pending')
        rounding['energy']=-1.
        with self.assertRaises(ValueError):
            summarize(panels,rounding)

    def test_pair_validation_rejects_partial_changed_geometry_and_unconverged_data(self):
        geometries = dict(rounded=[[0.,0.,0.]], recovered=[[.125,0.,0.]])
        from spice_historical_controls import content_hash
        pin = dict(pyscf=dict(nao=2,nelectron=2), spice={
            'dft_total_energy':dict(value=-1.), 'dft_total_gradient':dict(value=[[0.,0.,0.]]),
            'scf_dipole':dict(value=[0.,0.,0.]), 'scf_quadrupole':dict(value=np.zeros((3,3)).tolist())})
        rows = {}
        for label,xyz in geometries.items():
            rows[label] = dict(converged=True,cycles=3,geometry_sha256=content_hash(xyz),
                nao=2,nelectron=2,total_energy=-1.,scf_energy=-.9,dispersion_energy=-.1,
                gradient=[[.1,.2,.3]],scf_dipole=[0.,0.,1.],scf_quadrupole_raw=np.eye(3).tolist())
        entry = dict(status='converged',geometries=rows,geometry_response=paired_response(**rows))
        validate_pair(entry,pin,geometries)
        for kind in ('partial','geometry','scf','shape','finite','component','dispersion','response'):
            changed = copy.deepcopy(entry)
            row = changed['geometries']['rounded']
            if kind == 'partial':
                changed['geometries'].pop('recovered')
            elif kind == 'geometry':
                row['geometry_sha256']='wrong'
            elif kind == 'scf':
                row['converged']=False
            elif kind == 'shape':
                row['gradient']=[.1,.2,.3]
            elif kind == 'finite':
                row['scf_dipole'][0]=float('nan')
            elif kind == 'component':
                row['scf_energy']=float('nan')
            elif kind == 'dispersion':
                row['total_energy']=-2.
            else:
                changed['geometry_response']['energy']=.1
            with self.assertRaises(ValueError):
                validate_pair(changed,pin,geometries)

    def test_inputs_reject_reordered_records_and_changed_observables(self):
        root=Path(__file__).parent/'pins'
        paths=[root/f'spice_reference_{name}.json' for name in ('subset','provenance','sensitivity')]
        inputs=[json.loads(p.read_text()) for p in paths]
        self.assertEqual(len(validate_inputs(*inputs,*paths[:2])),14)
        for index in range(3):
            changed=copy.deepcopy(inputs)
            changed[index]['records'].reverse()
            with self.assertRaises(ValueError):
                validate_inputs(*changed,*paths[:2])
        changed=copy.deepcopy(inputs)
        changed[0]['records'][0]['spice']['scf_quadrupole']['value'][0][0]+=.1
        with self.assertRaises(ValueError):
            validate_inputs(*changed,*paths[:2])


if __name__ == '__main__':
    unittest.main()
