"""Instantaneous soft-core energy differences at fixed coordinates."""

from __future__ import annotations

from typing import NamedTuple

from .driver import Evaluate
from .neighbor import NeighborList
from .potentials.pair import CoulSoft, LJSoft


class PerturbationResult(NamedTuple):
    """Endpoint energies, B minus A and coupling derivatives in run energy units."""

    energy_a: float
    energy_b: float
    delta_energy: float
    derivative_a: float
    derivative_b: float


class SoftCorePerturbation:
    """Evaluate two couplings of LJSoft or CoulSoft with one neighbor list.

    Supply a neighbor list covering the pair cutoff and a LAMMPS units style.
    Use device="cuda" for device-resident endpoints. The default is "cpu".
    The term belongs exclusively to this driver for its lifetime.
    """

    def __init__(
        self,
        term: LJSoft | CoulSoft,
        neighbor: NeighborList,
        units: str | None = None,
        *,
        device: str = "cpu",
    ) -> None:
        if not isinstance(term, (LJSoft, CoulSoft)):
            raise TypeError("expected LJSoft or CoulSoft")
        self._driver = Evaluate(device=device, units=units)
        self._driver.set_neighbor(neighbor)
        self._first = term._unmounted_copy()
        self._driver.set_evaluator(self._first)
        self._driver._cpp._separate_endpoints()
        self._driver.set_evaluator(term)
        self._term = term

    def run(
        self, frame: object, lambda_a: float, lambda_b: float
    ) -> PerturbationResult:
        """Evaluate A then B without integration, leaving energy, forces and stress at B.

        Both couplings must lie in [0, 1], excluding 1 for powers below 1.
        Coincident interacting sites contribute at softened couplings and
        raise RuntimeError at the singular hard endpoint.
        Invalid couplings leave the Frame and supplied coupling unchanged.
        Changing coupling invalidates the term's previous derivative.
        """
        term = self._term
        self._first.lambda_ = lambda_a
        term.lambda_ = lambda_b
        self._driver.run(frame)
        energy_a = self._driver._cpp._energy_a
        energy_b = float(frame.meta["energy"])
        return PerturbationResult(
            energy_a,
            energy_b,
            energy_b - energy_a,
            self._first.dU_dlambda(),
            term.dU_dlambda(),
        )
