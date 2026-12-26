"""Offline UMP2 pin controls, without solving a molecule."""

import io
import json
import sys
import unittest
from unittest.mock import Mock, patch

import pin_scf


class PinScf(unittest.TestCase):
    def test_main_rejects_unconverged_ump2_before_correlation(self):
        pyscf = Mock(__version__="test")
        mf = pyscf.scf.UHF.return_value
        mf.converged = False
        mf.kernel.return_value = -1.0
        mf.spin_square.return_value = (0.75, 2)
        argv = [
            "pin_scf",
            "ump2",
            "--conv-tol-grad",
            "1e-11",
            "--max-cycle",
            "200",
            "--diis-space",
            "12",
        ]
        with (
            patch.dict(sys.modules, pyscf=pyscf),
            patch.object(pin_scf, "_mol", return_value=Mock(cart=True, nao=2, natm=1)),
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdout", new_callable=io.StringIO) as output,
        ):
            self.assertEqual(pin_scf.main(), 1)
        mf.set.assert_called_once_with(
            conv_tol_grad=1e-11, max_cycle=200, diis_space=12
        )
        pyscf.mp.UMP2.assert_not_called()
        record = json.loads(output.getvalue())
        self.assertFalse(record["ok"])
        self.assertFalse(record["converged"])
        self.assertNotIn("e_corr_ha", record)
