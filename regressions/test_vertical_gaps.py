"""Vertical ionization and attachment at fixed geometry leave the parent state unchanged."""

from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import cases
from methods.ipea import IpeaOrbitals
from model import Case
from systems import System, water


@dataclass(frozen=True)
class MethylHalide(Case):
    name: str
    halogen: int
    height: float  # z coordinate [Å]
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)


ROWS = [
    MethylHalide("ipea-f-cl-ch3f", 9, 1.39),
    MethylHalide("ipea-f-cl-ch3cl", 17, 1.83),
    MethylHalide("ipea-br-i-ch3br", 35, 1.94),
    MethylHalide("ipea-br-i-ch3i", 53, 2.14),
]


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
        check(f"{name}_bond_orders", abs(method.last_bond_orders() - neutral.last_bond_orders()), 0, "1")
        check(f"{name}_dipole", abs(method.last_dipole() - neutral.last_dipole()), 0, "e Bohr")
        charges = method.last_charges()
        check(f"{name}_charge_count", abs(len(charges) - len(neutral_charges)), 0, "count")
        check(f"{name}_charges", abs(charges - neutral_charges), 0, "e")
        for key, unit in (("charge", "e"), ("fx", "eV/A"), ("fy", "eV/A"), ("fz", "eV/A")):
            check(f"{name}_frame_{key}", abs(frame["atoms"][key] - reference["atoms"][key]), 0, unit)


@cases("row", [IpeaOrbitals()])
def test_ions_preserve_parent_orbitals(row, check):
    parent = row.parent()
    parent.calc_energy(water().frame())
    for name, vip, vea in (("removal", True, False), ("attachment", False, True), ("both", True, True)):
        method = row.parent()
        method.set_compute_vip(vip)
        method.set_compute_vea(vea)
        method.calc_forces(water().frame())
        # The same parent diagonalization and filling precede every daughter solve.
        check(f"{name}_levels", abs(method.last_orbital_energies() - parent.last_orbital_energies()), 0, "eV")
        check(f"{name}_occupations", abs(method.last_occupations() - parent.last_occupations()), 0, "e")
        check(f"{name}_gap", abs(method.last_homo_lumo_gap() - parent.last_homo_lumo_gap()), 0, "eV")
