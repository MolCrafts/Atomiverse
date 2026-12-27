"""Controls for the archived CIS comparator, run beside check.py."""

import json
import unittest
from pathlib import Path

import numpy as np
from check import check


class MethaneComparison(unittest.TestCase):
    def setUp(self):
        pin = json.loads(Path(__file__).with_name("ch4-singlet-20.json").read_text())
        self.cpu = np.column_stack(
            (
                np.full(20, pin["e_tot_ha"]),
                pin["excitation_ev"],
                pin["oscillator_strength"],
                pin["transition_dipole_au"],
            )
        )

    def test_rotated_multiplet(self):
        rows = self.cpu.copy()
        rows[5:7, 3:] = np.array([[0.6, 0.8], [-0.8, 0.6]]) @ rows[5:7, 3:]
        rows[5:7, 2] = (
            (2 / 3)
            * rows[5:7, 1]
            / 27.211386245988
            * np.sum(rows[5:7, 3:] ** 2, axis=1)
        )
        check("ch4", "singlet", rows, self.cpu)

    def test_weak_strength_drift(self):
        rows = self.cpu.copy()
        rows[12:15, 2] *= 1 + 1e-7
        check("ch4", "singlet", rows)
        with self.assertRaises(AssertionError):
            check("ch4", "singlet", rows, self.cpu)


if __name__ == "__main__":
    unittest.main()
