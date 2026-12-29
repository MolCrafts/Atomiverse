"""Soft-core energy differences and discrete switching work."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import pairwise
from math import fsum, isfinite
from typing import NamedTuple

from molpy import Frame

from .driver import Evaluate
from .neighbor import NeighborList
from .potentials.pair import CoulSoft, LJSoft
from .sampling import _topology
from .units import _reference


class PerturbationResult(NamedTuple):
    """Endpoint energies, B minus A and coupling derivatives in run energy units."""

    energy_a: float
    energy_b: float
    delta_energy: float
    derivative_a: float
    derivative_b: float


class SwitchingStep(NamedTuple):
    """One switch at a fixed geometry, labelled before evaluating the Frame."""

    trajectory_id: str | int
    step: int
    lambda_a: float
    lambda_b: float
    endpoints: PerturbationResult

    @property
    def increment(self) -> float:
        """Signed work in run energy units."""
        return self.endpoints.delta_energy


class SwitchingWork(NamedTuple):
    """Ordered switches and their summed work in run energy units."""

    units_style: str
    steps: tuple[SwitchingStep, ...]
    total_work: float

    @property
    def trajectory_id(self) -> str | int:
        return self.steps[0].trajectory_id

    @property
    def last_step(self) -> int:
        return self.steps[-1].step


class SoftCorePerturbation:
    """Evaluate two couplings of LJSoft or CoulSoft with one neighbor list.

    Supply a neighbor list covering the pair cutoff and a units style.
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

    def run(self, frame: object, lambda_a: float, lambda_b: float) -> PerturbationResult:
        """Evaluate A then B without integration, leaving energy, forces and stress at B.

        Both couplings must lie in [0, 1], excluding 1 for powers below 1.
        Coincident coupled sites contribute at softened couplings. Hard
        interacting overlaps raise RuntimeError, including same-group pairs
        at every coupling with cross_only=True.
        Invalid couplings leave the Frame and supplied coupling unchanged.
        Changing coupling invalidates the term's previous derivative.
        """
        term = self._term
        self._first.set_lambda(lambda_a)
        term.set_lambda(lambda_b)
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

    def switching_work(self, frames: Iterable[Frame], couplings: Iterable[float]) -> SwitchingWork:
        """Measure one trajectory of discrete soft-core switches in run energy units.

        Supply K pre-switch Frames and K+1 couplings in protocol order. Mark
        every Frame with the run units, a common trajectory_id and a unique
        integer step. Keep atom order, topology and LJ reference fixed.
        With cross_only=True, atoms.group_mask must also remain fixed.
        Only the energy change at each fixed geometry contributes to work.
        Each completed switch leaves its Frame at B, even for equal couplings
        or if a later input fails. No Frames are retained in the result.
        """
        if self._driver.device != "cpu":
            raise ValueError("switching_work requires device='cpu'")
        style = self._driver.units_style
        steps: list[SwitchingStep] = []
        seen = set()
        for (a, b), frame in zip(pairwise(couplings), frames, strict=True):
            trajectory = frame.meta.get("trajectory_id")
            step = frame.meta.get("step")
            if type(trajectory) not in (str, int) or (isinstance(trajectory, str) and not trajectory.strip()):
                raise ValueError("set trajectory_id to a nonempty string or integer")
            if steps and trajectory != steps[0].trajectory_id:
                raise ValueError("trajectory_id changed during switching")
            if type(step) is not int or step in seen:
                raise ValueError("set a unique integer step on each Frame")
            seen.add(step)
            if frame.meta.get("units_style") != style:
                raise ValueError("annotate each Frame with the run unit style")
            current = _topology(frame, include_groups=self._term.cross_only)
            current_reference = _reference(frame) if style == "lj" else None
            if not steps:
                topology, reference = current, current_reference
            elif current != topology:
                raise ValueError("atom identity or topology changed during switching")
            elif current_reference != reference:
                raise ValueError("LJ reference changed during switching")

            endpoints = self.run(frame, a, b)
            if not all(map(isfinite, endpoints)):
                raise ValueError("nonfinite switching energy, work or derivative")
            steps.append(SwitchingStep(trajectory, step, a, b, endpoints))

        if not steps:
            raise ValueError("provide at least two couplings and one Frame")
        return SwitchingWork(style, tuple(steps), fsum(record.increment for record in steps))
