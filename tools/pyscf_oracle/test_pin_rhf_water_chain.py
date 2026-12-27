"""Check resolved core and derivative contractions against unsliced PySCF."""

import unittest

import numpy as np
from pin_rhf_water_chain import core_derivatives, resolved_core, shell_gradient_jk
from pyscf import gto, scf
from pyscf.grad import rhf


class WaterChain(unittest.TestCase):
    def setUp(self):
        self.mol = gto.M(
            atom="O 0 0 0; H 0.1 0.74 0.58; H -0.2 -0.78 0.55",
            basis="sto-3g",
            cart=True,
            verbose=0,
        )

    def test_resolved_core_matches_pyscf_before_and_after_differentiation(self):
        for derivative, reference in [(False, scf.hf.get_hcore), (True, rhf.get_hcore)]:
            actual = resolved_core(self.mol, derivative)
            self.assertEqual(actual.dtype, np.longdouble)
            np.testing.assert_allclose(
                actual, reference(self.mol), rtol=1e-12, atol=1e-14
            )

    def test_core_derivatives_match_pyscf_in_both_bases(self):
        gradient = scf.RHF(self.mol).nuc_grad_method()
        reference = gradient.hcore_generator(self.mol)
        gradient.get_hcore = lambda mol: resolved_core(mol, derivative=True)
        for primitive in (False, True):
            derivative = core_derivatives(gradient, self.mol, primitive=primitive)
            for atom in range(self.mol.natm):
                actual = derivative(atom)
                self.assertEqual(actual.dtype, np.longdouble)
                np.testing.assert_allclose(
                    actual, reference(atom), rtol=1e-12, atol=1e-13
                )

    def test_shell_gradient_jk_matches_unsliced_derivatives(self):
        dm = scf.hf.init_guess_by_minao(self.mol)
        actual = shell_gradient_jk(self.mol, dm)
        self.assertEqual(actual.dtype, np.longdouble)
        np.testing.assert_allclose(
            actual, rhf.get_jk(self.mol, dm), rtol=1e-12, atol=1e-14
        )
