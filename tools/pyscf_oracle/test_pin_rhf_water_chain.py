"""Check the shell decomposition against PySCF on a fixed AO density."""

import unittest

import numpy as np
from pin_rhf_water_chain import shell_gradient_jk
from pyscf import gto, scf
from pyscf.grad import rhf


class WaterChain(unittest.TestCase):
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
