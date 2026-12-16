import unittest

from tools.qe_oracle.pin_nc_f_projectors import LIMITS, compare, control_of


def record(energy, value):
    return {"energy": energy, "forces": [value] * 6, "stress": [value] * 6}


class PinNcFProjectors(unittest.TestCase):
    def test_control_of_pairs_each_f_case_with_its_control(self):
        self.assertEqual(control_of("gamma-f"), "gamma-no-f")
        self.assertEqual(control_of("full222-f"), "full222-no-f")
        self.assertIsNone(control_of("gamma-no-f"))

    def test_compare_checks_totals_and_f_effect(self):
        pins = {"gamma-f": record(-3.0, 0.1), "gamma-no-f": record(-2.9, 0.2)}
        native = {"gamma-f": record(-3.0, 0.1), "gamma-no-f": record(-2.9, 0.2)}
        report, passed = compare(native, pins)
        self.assertTrue(passed)
        self.assertIn("f_effect", report[0])
        shifted = dict(native, **{"gamma-f": record(-3.0 + 2 * LIMITS["energy"], 0.1)})
        self.assertFalse(compare(shifted, pins)[1])
        with self.assertRaises(ValueError):
            compare({"other-f": record(-3.0, 0.1)}, pins)

    def test_compare_rejects_an_f_effect_below_the_energy_limit(self):
        pins = {"gamma-f": record(-3.0, 0.1), "gamma-no-f": record(-3.0, 0.2)}
        with self.assertRaises(ValueError):
            compare(dict(pins), pins)


if __name__ == "__main__":
    unittest.main()
