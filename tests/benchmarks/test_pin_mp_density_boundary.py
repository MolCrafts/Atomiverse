import unittest

from tools.qe_oracle.pin_mp_density_boundary import LIMITS, SMEARING_LIMIT, compare, parse


OUTPUT = """Program PWSCF v.7.6 starts
!    total energy              =     -4.0 Ry
     smearing contrib. (-TS)   =       0.004 Ry
convergence has been achieved in  9 iterations
Forces acting on atoms (cartesian axes, Ry/au):

atom    1 type  1   force =     2.0    4.0    6.0
total   stress  (Ry/bohr**3)                   (kbar)     P=       -5.04
1 4 5 0 0 0
4 2 6 0 0 0
5 6 3 0 0 0
JOB DONE.
"""


def record(energy, smearing):
    return {"energy": energy, "smearing": smearing, "forces": [0.1] * 3, "stress": [0.2] * 6}


class PinMpDensityBoundary(unittest.TestCase):
    def test_parse_reads_totals_and_smearing_term(self):
        pin = parse(OUTPUT, 1)
        self.assertEqual(pin["energy"], -2)
        self.assertEqual(pin["forces"], [1, 2, 3])
        self.assertEqual(pin["smearing"], 0.002)
        self.assertIn(3, pin["lines"])

    def test_parse_rejects_missing_or_repeated_smearing_term(self):
        line = "     smearing contrib. (-TS)   =       0.004 Ry\n"
        for text in (OUTPUT.replace(line, ""), OUTPUT.replace(line, 2 * line)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text, 1)

    def test_compare_checks_totals_and_smearing(self):
        pins = {"reference": record(-2.0, 0.002)}
        self.assertTrue(compare({"reference": record(-2.0, 0.002)}, pins)[1])
        shifted = record(-2.0 + 2 * LIMITS["energy"], 0.002)
        self.assertFalse(compare({"reference": shifted}, pins)[1])
        smeared = record(-2.0, 0.002 + 2 * SMEARING_LIMIT)
        self.assertFalse(compare({"reference": smeared}, pins)[1])
        with self.assertRaises(ValueError):
            compare({"other": record(-2.0, 0.002)}, pins)


if __name__ == "__main__":
    unittest.main()
