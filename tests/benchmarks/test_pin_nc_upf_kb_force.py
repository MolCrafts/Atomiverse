import unittest

from tools.qe_oracle.pin_nc_upf_kb_force import compare, parse


OUTPUT = """Program PWSCF v.7.6 starts
! total energy = -4 Ry
smearing contrib. (-TS) = -0.2 Ry
convergence has been achieved
Forces acting on atoms (cartesian axes, Ry/au):
atom 1 type 1 force = 2 4 6
atom 2 type 1 force = -2 -4 -6
The non-local contrib.  to forces
atom 1 type 1 force = 0.2 0.4 0.6
atom 2 type 1 force = -0.2 -0.4 -0.6
The ionic contribution to forces
atom 2 type 1 force = 12 12 12
total stress (Ry/bohr**3) (kbar)
1 4 5 0 0 0
4 2 6 0 0 0
5 6 3 0 0 0
JOB DONE.
"""


class PinNcUpfKbForce(unittest.TestCase):
    def test_parse_distinguishes_total_and_kb(self):
        pin = parse(OUTPUT)
        self.assertEqual(pin["energy"], -2)
        self.assertEqual(pin["forces"], [1, 2, 3, -1, -2, -3])
        self.assertEqual(pin["kb"], [0.1, 0.2, 0.3, -0.1, -0.2, -0.3])
        for index, value in enumerate(pin["stress"], 1):
            self.assertAlmostEqual(value / pin["stress"][0], index)

    def test_parse_rejects_unqualified_output(self):
        for original, replacement in (
            ("7.6", "7.5"), ("JOB DONE.", ""), ("convergence has been achieved", ""),
            ("-4 Ry", "nan Ry"), ("-0.2 Ry", "0 Ry"), ("5 6 3 0 0 0", ""),
            ("atom 2 type 1 force = -0.2 -0.4 -0.6", ""),
            ("-0.2 -0.4 -0.6", "0.2 -0.4 -0.6"),
            ("-0.2 -0.4 -0.6", "-0.2 -0.4 0.0002"),
            ("atom 2 type", "atom 1 type"), ("non-local", "local"),
        ):
            with self.subTest(original=original), self.assertRaises(ValueError):
                parse(OUTPUT.replace(original, replacement))

    def test_compare_accepts_residuals_within_every_limit(self):
        pin = {"energy": -7.7, "forces": [0.02] * 6, "stress": [-0.006] * 6}
        native = {"energy": -7.7 + 9e-6, "forces": [0.02 - 9e-5] * 6,
                  "stress": [-0.006 + 1.9e-3] * 6}
        self.assertTrue(compare(native, pin)["passed"])

    def test_compare_rejects_any_component_over_its_limit(self):
        pin = {"energy": -7.7, "forces": [0.02] * 6, "stress": [-0.006] * 6}
        for key, index, shift in (("energy", None, 2e-5), ("forces", 4, 2e-4),
                                  ("stress", 5, 3e-3)):
            with self.subTest(key=key):
                native = {name: list(value) if isinstance(value, list) else value
                          for name, value in pin.items()}
                if index is None:
                    native[key] += shift
                else:
                    native[key][index] += shift
                self.assertFalse(compare(native, pin)["passed"])
        with self.assertRaises(ValueError):
            compare(dict(pin, forces=[float("nan")] * 6), pin)
