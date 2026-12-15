import unittest

from tools.qe_oracle.pin_nc_upf_v1 import parse


OUTPUT = '''Program PWSCF v.7.6 starts
! total energy = -20 Ry
! total energy = -18 Ry
smearing contrib. (-TS) = -1 Ry
convergence has been achieved in 12 iterations
Forces acting on atoms (cartesian axes, Ry/au):

atom 1 type 1 force = 1 2 3
atom 2 type 1 force = -1 -2 -3
The non-local contrib. to forces
atom 1 type 1 force = 8 8 8
total   stress  (Ry/bohr**3) (kbar)
1 4 5 0 0 0
4 2 6 0 0 0
5 6 3 0 0 0
JOB DONE.
'''


class PinNcUpfV1(unittest.TestCase):
    def test_parse_total_observables(self):
        result = parse(OUTPUT)
        self.assertEqual(result['energy'], -9)
        self.assertEqual(result['forces'], [.5, 1, 1.5, -.5, -1, -1.5])
        for index, value in enumerate(result['stress'], 1):
            self.assertAlmostEqual(value / index, 13.605693 / .5291772083**3)

    def test_parse_rejects_incomplete_or_invalid_output(self):
        for token in ('7.6 ', 'JOB DONE.', 'convergence has been achieved', '-18',
                      'atom 2', '-1 -2 -3', '5 6 3', '4 2 6'):
            with self.subTest(token=token), self.assertRaises(ValueError):
                parse(OUTPUT.replace(token, 'nan'))


if __name__ == '__main__':
    unittest.main()
