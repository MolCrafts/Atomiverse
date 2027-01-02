"""AM1, RM1, MNDO and PM3: systems, calls and rows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from atomiverse._binding import _cpp
from model import _ISOLATED, _SQM, FORCE, SYMMETRY, Case, Method, _tilted_methylene, classical, evaluator
from systems import (
    System,
    methanoate,
    water,
    water_pair,
)


def hydroxyl() -> System:
    return System(np.array([8, 1]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]))


@dataclass(frozen=True)
class NddoElectronCount(Case):
    name: str
    method: str
    charge: int = 0
    multiplicity: int = 1
    system: Callable[[], System] = water
    needs: tuple[str, ...] = ("ATV_BUILD_SEMIEMPIRICAL",)

    def devices(self):
        yield "cpu"
        if self.charge == 0 and hasattr(_cpp, "_CudaAM1") and _cpp._cuda_precision == "double":
            yield "cuda"


ORBITAL_COUNTS = [
    NddoElectronCount("am1-orbitals", "AM1"),
    NddoElectronCount("am1-doublet-orbitals", "AM1", 1, 2),
    NddoElectronCount("am1-hydroxyl-orbitals", "AM1", multiplicity=2, system=hydroxyl),
    NddoElectronCount("am1-triplet-orbitals", "AM1", 0, 3),
    NddoElectronCount("mndo-orbitals", "MNDO"),
    NddoElectronCount("pm3-orbitals", "PM3"),
    NddoElectronCount("rm1-orbitals", "RM1"),
]


def _molecular_rows(frame, _want):
    """The mounted force is the energy gradient across both water molecules."""
    frame.box = None
    device = "cuda" if hasattr(_cpp, "_CudaAM1") else "cpu"
    method = atv.semiempirical.AM1(device=device)
    method.set_convergence(1e-12, 1e-12)
    driver = atv.Evaluate(device=device, units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(8.0, 0.0))
    driver.set_evaluator(method).run(frame)


# fmt: off
METHODS = [
    # semiempirical methods
    Method("am1", water, evaluator(lambda: atv.semiempirical.AM1()), _ISOLATED, (_SQM,)),
    Method("am1-charge", methanoate, evaluator(lambda: atv.semiempirical.AM1(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("am1-uhf", _tilted_methylene, classical(3.0, lambda: atv.semiempirical.AM1(multiplicity=3)), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_EVALUATE", "ATV_BUILD_NEIGHBOR")),
    Method("rm1", water, evaluator(lambda: atv.semiempirical.RM1()), _ISOLATED, (_SQM,)),
    Method("mndo", water, evaluator(lambda: atv.semiempirical.MNDO()), _ISOLATED, (_SQM,)),
    Method("mndo-charge", methanoate, evaluator(lambda: atv.semiempirical.MNDO(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("nddo-molecular-neighbors", water_pair, _molecular_rows, frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_EVALUATE", "ATV_BUILD_NEIGHBOR")),
    Method("nddo-molecular-neighbors-cpu", water, classical(2.0, lambda: atv.semiempirical.AM1()), frozenset({FORCE, SYMMETRY}), (_SQM, "ATV_BUILD_EVALUATE", "ATV_BUILD_NEIGHBOR")),
    Method("pddg-pm3", water, evaluator(lambda: atv.semiempirical.PDDGPM3()), _ISOLATED, (_SQM,)),
    Method("pm3", water, evaluator(lambda: atv.semiempirical.PM3()), _ISOLATED, (_SQM,)),
    Method("pm3-charge", methanoate, evaluator(lambda: atv.semiempirical.PM3(charge=-1)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
]
# fmt: on


@dataclass(frozen=True)
class NddoDipole(Case):
    method: str
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    @property
    def name(self):
        return f"{self.method.lower()}-dipole"

    devices = ("cpu", "cuda") if hasattr(_cpp, "_CudaAM1") and _cpp._cuda_precision == "double" else ("cpu",)

    def solve(self, geometry, device):
        method = getattr(atv.semiempirical, self.method)(device=device)
        method.set_convergence(1e-11, 1e-12)
        frame = geometry.frame()
        if device == "cuda":
            frame.box = None
        return method.calc_energy(frame)


NDDO_DIPOLES = [NddoDipole(name) for name in ("AM1", "RM1", "MNDO", "PM3")]


DENSITIES = [
    NddoElectronCount("am1-density", "AM1"),
    NddoElectronCount("am1-doublet-density", "AM1", 1, 2),
    NddoElectronCount("am1-triplet-density", "AM1", 0, 3),
    NddoElectronCount("mndo-density", "MNDO"),
    NddoElectronCount("pm3-density", "PM3"),
    NddoElectronCount("rm1-density", "RM1"),
]


class Am1Spin(Case):
    """A water cation has seven valence electrons and one excess alpha electron."""

    name = "am1-uhf-spin"
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    def result(self):
        return atv.semiempirical.AM1(charge=1, multiplicity=2).calc_energy(water().frame())
