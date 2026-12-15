import unittest

from tools.qe_oracle.pin_nlcc import LIMITS, SMEARING_LIMIT, compare, parse


def output(core, smearing):
    label = " + core correction" if core else ""
    term = "     smearing contrib. (-TS)   =      -0.004 Ry\n" if smearing else ""
    return f"""Program PWSCF v.7.6 starts
     Pseudo is Norm-conserving{label}, Zval =  4.0
!    total energy              =     -4.0 Ry
{term}convergence has been achieved in  9 iterations
Forces acting on atoms (cartesian axes, Ry/au):

atom    1 type  1   force =     2.0    4.0    6.0
total   stress  (Ry/bohr**3)                   (kbar)     P=       -5.04
1 4 5 0 0 0
4 2 6 0 0 0
5 6 3 0 0 0
JOB DONE.
"""


def record(energy, force=0.1):
    return {"energy": energy, "smearing": 0.0, "forces": [force] * 3, "stress": [0.2] * 6}


class PinNlcc(unittest.TestCase):
    def test_parse_reads_totals_and_optional_smearing_term(self):
        pin = parse(output(True, True), 1, True)
        self.assertEqual(pin["energy"], -2)
        self.assertEqual(pin["forces"], [1, 2, 3])
        self.assertEqual(pin["smearing"], -0.002)
        self.assertEqual(parse(output(False, False), 1, False)["smearing"], 0)

    def test_parse_rejects_wrong_core_control(self):
        for core in (True, False):
            with self.subTest(core=core), self.assertRaises(ValueError):
                parse(output(core, False), 1, not core)

    def test_compare_checks_totals_and_core_effect(self):
        pins = {"uks-off": record(-2.0), "uks-on": record(-2.1, 0.2)}
        pins["uks-on"]["stress"] = [0.3] * 6
        self.assertTrue(compare(dict(pins), pins)[1])
        shifted = dict(pins, **{"uks-on": dict(pins["uks-on"], energy=-2.1 + 2 * LIMITS["energy"])})
        self.assertFalse(compare(shifted, pins)[1])
        smeared = dict(pins, **{"uks-off": dict(pins["uks-off"], smearing=2 * SMEARING_LIMIT)})
        self.assertFalse(compare(smeared, pins)[1])
        # A core effect below the limits cannot prove the core is applied.
        flat = {"uks-off": record(-2.0), "uks-on": record(-2.0)}
        self.assertFalse(compare(flat, flat)[1])
        with self.assertRaises(ValueError):
            compare({"other": record(-2.0)}, pins)


if __name__ == "__main__":
    unittest.main()
