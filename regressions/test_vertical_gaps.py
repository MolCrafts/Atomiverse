"""Vertical ionization and attachment at fixed geometry leave the parent state unchanged."""

from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import cases
from model import Case
from systems import System


@dataclass(frozen=True)
class MethylHalide(Case):
    name: str
    halogen: int
    height: float  # z coordinate [Å]
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)


ROWS = [MethylHalide("ipea-f-cl-ch3f", 9, 1.39), MethylHalide("ipea-f-cl-ch3cl", 17, 1.83)]


@cases("row", ROWS)
def test_ions_preserve_neutral_results(row, check):
    system = System(
        np.array([6, row.halogen, 1, 1, 1]),
        np.array(
            [[0, 0, 0], [0.08, -0.06, row.height], [1.03, 0.06, -0.37], [-0.50, 0.91, -0.33], [-0.57, -0.84, -0.42]]
        ),
    )
    neutral = atv.semiempirical.IPEA()
    neutral.set_convergence(2e-7)
    reference = system.frame()
    neutral.calc_forces(reference)
    neutral_charges = neutral.last_charges()

    for name, vip, vea in (("removal", True, False), ("attachment", False, True), ("both", True, True)):
        method = atv.semiempirical.IPEA()
        method.set_convergence(neutral.tol)
        spin = 2 if vip and vea else None
        method.set_compute_vip(vip, spin)
        method.set_compute_vea(vea, spin)
        frame = system.frame()
        method.calc_forces(frame)
        assert np.isfinite(method.last_vip()) == vip
        assert np.isfinite(method.last_vea()) == vea
        # The same neutral solve precedes every ion, so all differences must be exactly zero.
        check(f"{name}_energy", abs(method.last_energy() - neutral.last_energy()), 0, "eV")
        check(f"{name}_frame_energy", abs(frame.meta["energy"] - neutral.last_energy()), 0, "eV")
        check(f"{name}_iterations", abs(method.last_scc_iterations() - neutral.last_scc_iterations()), 0, "count")
        check(f"{name}_residual", abs(method.last_scc_residual() - neutral.last_scc_residual()), 0, "e")
        charges = method.last_charges()
        check(f"{name}_charge_count", abs(len(charges) - len(neutral_charges)), 0, "count")
        check(f"{name}_charges", abs(charges - neutral_charges), 0, "e")
        for key, unit in (("charge", "e"), ("fx", "eV/A"), ("fy", "eV/A"), ("fz", "eV/A")):
            check(f"{name}_frame_{key}", abs(frame["atoms"][key] - reference["atoms"][key]), 0, unit)
