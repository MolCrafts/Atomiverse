import unittest

from tools.qe_oracle.pin_periodic_dispersion import LIMITS, compare, parse


OUTPUT = """Program PWSCF v.7.6 starts
!    total energy              =     -4.0 Ry
convergence has been achieved in  9 iterations
Forces acting on atoms (cartesian axes, Ry/au):

atom    1 type  1   force =     2.0    4.0    6.0
atom    2 type  2   force =    -2.0   -4.0   -6.0
The non-local contrib.  to forces
atom    1 type  1   force =     9.0    9.0    9.0
total   stress  (Ry/bohr**3)                   (kbar)     P=       -5.04
1 4 5 0 0 0
4 2 6 0 0 0
5 6 3 0 0 0
JOB DONE.
"""


def record(energy, value):
    return {"energy": energy, "forces": [value] * 6, "stress": [value] * 6}


class PinPeriodicDispersion(unittest.TestCase):
    def test_parse_reads_total_block_in_atom_order(self):
        pin = parse(OUTPUT, 2)
        self.assertEqual(pin["energy"], -2)
        self.assertEqual(pin["forces"], [1, 2, 3, -1, -2, -3])
        for index, value in enumerate(pin["stress"], 1):
            self.assertAlmostEqual(value / pin["stress"][0], index)

    def test_parse_rejects_unqualified_output(self):
        for original, replacement in (
            ("7.6", "7.5"), ("JOB DONE.", ""), ("convergence has been achieved", ""),
            ("-4.0 Ry", "nan Ry"), ("atom    2 type", "atom    1 type"),
        ):
            with self.subTest(original=original), self.assertRaises(ValueError):
                parse(OUTPUT.replace(original, replacement), 2)

    def test_parse_records_the_d2_correction_line(self):
        line = "     Dispersion Correction     =      -0.00215664 Ry\n"
        self.assertNotIn("dispersion_ry", parse(OUTPUT, 2))
        pin = parse(OUTPUT.replace("JOB DONE.", line + "JOB DONE."), 2)
        self.assertEqual(pin["dispersion_ry"], -0.00215664)
        with self.assertRaises(ValueError):
            parse(OUTPUT.replace("JOB DONE.", 2 * line + "JOB DONE."), 2)

    def test_compare_checks_totals_and_corrections(self):
        pins = {"w-off": record(-15.0, 0.1), "w-bj": record(-15.001, 0.2),
                "w-bj-atm": record(-15.0011, 0.3)}
        native = {name: dict(value) for name, value in pins.items()}
        report, passed = compare(native, pins)
        self.assertTrue(passed)
        self.assertEqual(set(report[1]["corrections"]), {"w-off", "w-bj"})
        # A total inside its limit can still carry a wrong correction.
        shifted = dict(native, **{"w-bj": record(-15.001 + 0.5 * LIMITS["energy"], 0.2)})
        self.assertFalse(compare(shifted, pins)[1])
        # A correction that leaves the energy unchanged is rejected.
        flat = {name: record(-15.0, 0.1) for name in pins}
        self.assertFalse(compare(flat, flat)[1])
        # Unless QE printed a D2 correction of exactly zero.
        below = {"w-off": record(-15.0, 0.1), "w-below": dict(record(-15.0, 0.1), dispersion_ry=0.0)}
        self.assertTrue(compare(below, below)[1])


if __name__ == "__main__":
    unittest.main()
