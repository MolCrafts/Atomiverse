"""Check the shell decomposition against PySCF on a fixed AO density."""

import unittest

import numpy as np
from pin_rhf_water_chain import resolved_core, shell_gradient_jk
from pyscf import gto, scf
from pyscf.grad import rhf


class WaterChain(unittest.TestCase):
    def test_resolved_core_matches_pyscf_before_and_after_differentiation(self):
        mol = gto.M(
            atom="O 0 0 0; H 0.1 0.74 0.58; H -0.2 -0.78 0.55",
            basis="sto-3g",
            cart=True,
            verbose=0,
        )
        for derivative, reference in [(False, scf.hf.get_hcore), (True, rhf.get_hcore)]:
            actual = resolved_core(mol, derivative)
            self.assertEqual(actual.dtype, np.longdouble)
            np.testing.assert_allclose(actual, reference(mol), rtol=1e-12, atol=1e-14)

    def test_shell_gradient_jk_matches_unsliced_derivatives(self):
        mol = gto.M(
            atom="O 0 0 0; H 0.1 0.74 0.58; H -0.2 -0.78 0.55",
            basis="sto-3g",
            cart=True,
            verbose=0,
        )
        dm = scf.hf.init_guess_by_minao(mol)
        actual = shell_gradient_jk(mol, dm)
        self.assertEqual(actual.dtype, np.longdouble)
        np.testing.assert_allclose(actual, rhf.get_jk(mol, dm), rtol=1e-12, atol=1e-14)
