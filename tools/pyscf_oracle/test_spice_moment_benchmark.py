#!/usr/bin/env python3
"""Offline harness input/CLI regression checks; no PySCF, SCF or CTest.

Run with --native <build>/bin/bench_spice_multipoles. Frozen unit calls only.
"""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('moment_bench', ROOT / 'benchmarks/perf/scf/bench_spice_multipoles.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
NATIVE = None


class MomentBenchmarkInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin, cases = driver.load_fixture(driver.DEFAULT_FIXTURE)
        # A small self-contained runtime fixture, using existing frozen pins.
        cls.pin = {k: v for k, v in pin.items() if k not in ('cases', 'performance_geometry')}
        cls.pin['cases'] = [cases['water']]
        cls.pin['performance_geometry'] = cases['water_translated']

    def run_native(self, pin=None, options=(), system='water', repeat='1', backend='cpu'):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.json'
            path.write_text(json.dumps(self.pin if pin is None else pin))
            return subprocess.run([str(NATIVE), '--backend', backend, '--fixture', str(path),
                                   '--systems', system, '--repeat', repeat, *options],
                                  text=True, capture_output=True)

    def test_explicit_selection_and_rejection(self):
        names = driver.select_systems('water,translated-water,water-cation,iodomethane,translated-cation,spice_103147721_0')
        self.assertEqual([driver.SYSTEMS[n] for n in names],
                         ['water', 'water_translated', 'water_cation', 'methyl_iodide', 'water_cation_translated', 'spice_103147721_0'])
        for bad in ('', 'water,', ',water', 'water,water', 'methyl_iodide', 'unknown', 'water, water'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    driver.select_systems(bad)
                run = self.run_native(system=bad)
                self.assertNotEqual(run.returncode, 0)

    def test_runtime_density_and_geometry_are_consumed(self):
        pin = copy.deepcopy(self.pin)
        c = pin['cases'][0]
        # A zero density in a +10 ion: moments are purely nuclear. Translate
        # every coordinate too. Both geometry and density differ from compiled
        # pins, so a synthetic or hard-coded workload fails this regression.
        c['charge'], c['nelec'] = 10, [0, 0]
        n = c['nao']
        c['density_sph'] = c['density_spin'] = [[0.] * n for _ in range(n)]
        c['coords_bohr'] = [[r[0]+.4, r[1]-.2, r[2]+.3] for r in c['coords_bohr']]
        z, xyz = c['effective_charges'], c['coords_bohr']
        c['dipole'] = [sum(za*r[a] for za, r in zip(z, xyz)) for a in range(3)]
        c['quadrupole_raw'] = [[sum(za*r[a]*r[b] for za, r in zip(z, xyz)) for b in range(3)] for a in range(3)]
        run = self.run_native(pin)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(next(s.removeprefix('ATV_BENCH ') for s in run.stdout.splitlines() if s.startswith('ATV_BENCH ')))
        self.assertEqual(result['charge'], 10)
        self.assertEqual(result['density_electrons'], 0)
        self.assertLess(result['dipole_error_au'], 1e-12)
        self.assertLess(result['quadrupole_error_au'], 1e-12)
        self.assertEqual(len(result['times_s']), 2)

    def test_invalid_fixture_parameters_reject(self):
        for change in ('origin', 'basis', 'ecp', 'density', 'charge', 'spin', 'missing'):
            pin = copy.deepcopy(self.pin)
            c = pin['cases'][0]
            if change == 'origin':
                pin['settings']['origin_bohr'] = [1, 0, 0]
            elif change == 'basis':
                c['basis_parameters']['H'][0][1][0] *= 2
            elif change == 'ecp':
                c['ecp_parameters'] = {'I': [28, []]}
            elif change == 'density':
                c['density_spin'][0].pop()
            elif change == 'charge':
                c['charge'] = 1
            elif change == 'spin':
                c['spin'] = 1
            elif change == 'missing':
                c['name'] = 'wrong-water'
            with self.subTest(change=change):
                run = self.run_native(pin)
                self.assertNotEqual(run.returncode, 0)
                self.assertNotIn('ATV_BENCH ', run.stdout)

    def test_python_loader_rejects_settings_and_duplicate_records(self):
        for change in ('units', 'origin', 'basis', 'schema', 'duplicate'):
            pin = copy.deepcopy(self.pin)
            if change == 'units':
                pin['units'] = 'Angstrom'
            elif change == 'origin':
                pin['settings']['origin_bohr'] = [0, 1, 0]
            elif change == 'basis':
                pin['settings']['basis'] = 'sto-3g'
            elif change == 'schema':
                pin['schema'] = 2
            else:
                pin['cases'].append(pin['cases'][0])
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'fixture.json'
                path.write_text(json.dumps(pin))
                with self.assertRaises(ValueError):
                    driver.load_fixture(path)

    def test_cli_rejects_unsupported_backend_repeat_and_duplicates(self):
        for kwargs in (dict(backend='cuda'), dict(repeat='0'), dict(repeat='-1'),
                       dict(repeat='3x'), dict(options=['--systems', 'water']), dict(options=['--bogus', 'value'])):
            with self.subTest(kwargs=kwargs):
                run = self.run_native(**kwargs)
                self.assertNotEqual(run.returncode, 0)
                self.assertNotIn('ATV_BENCH ', run.stdout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    args, rest = parser.parse_known_args()
    NATIVE = args.native.resolve()
    unittest.main(argv=[__file__, *rest])
