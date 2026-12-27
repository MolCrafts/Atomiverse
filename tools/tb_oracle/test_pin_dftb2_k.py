"""Offline unit checks for the diamond GEN conversion."""

import unittest

from pin_dftb2_k import BOHR, GEN_SCALE, scale_gen


class PinDftb2K(unittest.TestCase):
    def test_scale_gen_preserves_bohr_geometry_and_atom_labels(self):
        gen = "1 S\nC\n1 1 0.01 0 -1\n1 0 0\n3.567 0 0\n0 4 0\n0 1 5\n"
        rows = scale_gen(gen, GEN_SCALE).splitlines()
        self.assertEqual(rows[:2], ["1 S", "C"])
        self.assertEqual(rows[2].split()[:2], ["1", "1"])
        for raw, matched in zip(gen.splitlines()[2:], rows[2:], strict=True):
            for x, y in zip(raw.split()[-3:], matched.split()[-3:], strict=True):
                self.assertAlmostEqual(float(x) / BOHR, float(y) / 0.529177249)
