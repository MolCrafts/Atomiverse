"""GFN1-xTB: systems, calls and rows."""

from __future__ import annotations

import atomiverse as atv
import numpy as np
from atomiverse._binding import _cpp
from model import _ISOLATED, _SQM, FORCE, STRESS, SYMMETRY, Case, Method, classical, energy_only, evaluator
from systems import (
    System,
    bromoiodomethane_water,
    chlorofluoromethane_gfn1,
    phosphine_sulfide,
    water,
    water_box,
    water_pair,
)


def _silylborane():
    """Distorted H2B-SiH3 in Angstrom."""
    return System(
        np.array([5, 14, 1, 1, 1, 1, 1]),
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.03, -0.04, 2.01],
                [1.05, 0.03, -0.58],
                [-1.0, -0.04, -0.64],
                [0.07, 1.41, 2.52],
                [1.23, -0.71, 2.49],
                [-1.19, -0.69, 2.46],
            ]
        ),
    )


class Gfn1Dipole(Case):
    """Molecular dipole of the water cation at the input origin."""

    name = "gfn1-dipole"
    needs = (_SQM,)

    def dipole(self, system):
        method = atv.semiempirical.GFN1(charge=1, multiplicity=2)
        method.set_convergence(2e-9)
        method.calc_energy(system.frame())
        return method.last_dipole()


def gfn1_field():
    method = atv.semiempirical.GFN1(device="cuda" if hasattr(_cpp, "_CudaGFN1") else "cpu")
    method.set_electric_field((0.001, -0.001, 0.0005))
    return method


def _gfn1_alpb():
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(atv.semiempirical.ALPB("water"))
    return method


def _gfn1_gbsa():
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(atv.semiempirical.GBSA("water"))
    return method


def gfn1_wiberg_backends(row):
    yield "cpu", row.orders
    if hasattr(_cpp, "_CudaGFN1"):
        yield "cuda", _cuda_orders


def _cuda_orders(system):
    method = atv.semiempirical.GFN1(electronic_temperature=10000, device="cuda")
    method.set_convergence(2e-9)
    method.calc_energy(system.frame())
    return method.last_bond_orders()


def _gfn1_open_shell():
    device = "cuda" if hasattr(_cpp, "_CudaGFN1") else "cpu"
    method = atv.semiempirical.GFN1(charge=1, multiplicity=2, electronic_temperature=10000, device=device)
    method.set_convergence(1e-11)
    return method


def _gfn1_gap(frame):
    method = atv.semiempirical.GFN1(electronic_temperature=10000)
    method.set_convergence(1e-11)
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


def _gfn1_force_gap(frame):
    device = "cuda" if hasattr(_cpp, "_CudaGFN1") else "cpu"
    method = atv.semiempirical.GFN1(electronic_temperature=300, device=device)
    method.set_convergence(1e-11)
    method.calc_forces(frame)
    return method.last_homo_lumo_gap()


# fmt: off
METHODS = [
    Method("gfn1", water, evaluator(lambda: atv.semiempirical.GFN1()), _ISOLATED, (_SQM,)),
    Method("gfn1-alpb", water, evaluator(_gfn1_alpb), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-b-si", _silylborane, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-br-i", bromoiodomethane_water, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-f-cl", chlorofluoromethane_gfn1, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-f-cl-cuda", chlorofluoromethane_gfn1, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300, device="cuda")), _ISOLATED, (_SQM, "ATV_BUILD_CUDA")),
    Method("gfn1-field", water, evaluator(gfn1_field), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-gbsa", water, evaluator(_gfn1_gbsa), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-open-shell", water, evaluator(_gfn1_open_shell), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn1-orbitals", water, energy_only(_gfn1_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn1-orbitals-forces", water, energy_only(_gfn1_force_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn1-neighbors", water_pair, classical(6., atv.semiempirical.GFN1), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_NEIGHBOR", "ATV_BUILD_EVALUATE")),
    Method("gfn1-periodic", water_box, evaluator(lambda: atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)), frozenset({FORCE}), (_SQM,)),
    Method("gfn1-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN1(electronic_temperature=300)), _ISOLATED, (_SQM,)),
    Method("gfn1-stress", water_box, evaluator(lambda: atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)), frozenset({STRESS}), (_SQM,)),
]
# fmt: on
