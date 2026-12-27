"""Force-gate controls on the stored observations, independent of SCF."""

import unittest
from pathlib import Path

import numpy as np
from check import check_forces
from compare import observations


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
