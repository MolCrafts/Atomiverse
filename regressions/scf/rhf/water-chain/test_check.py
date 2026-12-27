"""Force-gate controls on the stored observations, independent of SCF."""

import unittest
from pathlib import Path

import numpy as np
from check import check_forces, observations
from compare import check_fixed_density


class ForceGate(unittest.TestCase):
    def test_signed_components(self):
        pins = observations(Path(__file__).with_name("pyscf.jsonl"))
        for key, changes in [
            ((30, None), [(43, 0)]),
            ((30, None), [(43, 0), (46, 0)]),
            ((22, 5), [(3, 0)]),
            ((23, None), [(33, 0)]),
            ((30, None), [(0, 1)]),
        ]:
            with self.subTest(key=key, changes=changes):
                pin = pins[key]
                actual = np.array(pin["forces_au"])
                if len(changes) == 2:
                    actual[46, 0] = -actual[43, 0]
                    pin = dict(pin, forces_au=actual.tolist())
                self.assertTrue(check_forces(pin, actual, {}))
                for index in changes:
                    if index in ((33, 0), (0, 1)):
                        actual[index] += 2e-6
                    else:
                        actual[index] *= 1.000000004
                result = {}
                self.assertFalse(check_forces(pin, actual, result))
                if changes[0][0] in (43, 3):
                    self.assertLess(result["max_abs_au"], 1e-6)

    def test_fixed_density_rejects_derivative_drift_and_failed_checks(self):
        pin = observations(Path(__file__).with_name("pyscf.jsonl"))[30, None]
        alternate = np.array(pin["forces_au"])
        case = dict(
            pin,
            mode="direct",
            threads=8,
            alternate_jk_threads=1,
            cached=False,
            group="C2v",
            derivative_screening=1e-20,
            physical_commutator=0,
            history=[pin["last"], dict(pin["canonical"], canonical_check=True)],
            alternate_jk_au=alternate,
            translated_core_au=pin["forces_au"],
            primitive_core_au=pin["forces_au"],
        )
        self.assertTrue(check_fixed_density(pin, case)["passed"])
        with self.assertRaises(ValueError):
            check_fixed_density(pin, dict(case, derivative_screening=1e-14))
        alternate[43, 0] *= 1.000000004
        self.assertFalse(check_fixed_density(pin, case)["passed"])
        for field in ("translated_core_au", "primitive_core_au"):
            changed = dict(case, alternate_jk_au=pin["forces_au"])
            changed[field] = alternate
            self.assertFalse(check_fixed_density(pin, changed)["passed"])
        for index in (0, 1):
            history = case["history"].copy()
            history[index] = dict(history[index], density=pin["density_tol"])
            with self.assertRaises(ValueError):
                check_fixed_density(pin, dict(case, history=history))
