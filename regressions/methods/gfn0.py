"""GFN0-xTB: systems, calls and rows."""

from __future__ import annotations

from dataclasses import replace

import atomiverse as atv
from atomiverse._binding import _cpp
from model import _ISOLATED, _PAIRS, _SQM, FORCE, SYMMETRY, Method, classical, energy_only, evaluator
from systems import (
    bromoiodomethane,
    chlorofluoromethane,
    phosphine_sulfide,
    tilted_silylborane,
    water,
    water_pair,
)


def _gfn0_gap(frame):
    method = atv.semiempirical.GFN0(charge=1, multiplicity=2, electronic_temperature=4000)
    method.calc_energy(frame)
    return method.last_homo_lumo_gap()


def _evaluate(frame, want):
    device = "cuda" if hasattr(_cpp, "_CudaEvaluate") else "cpu"
    driver = atv.Evaluate(device=device, units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))
    driver.set_evaluator(atv.semiempirical.GFN0(device=device, with_forces=True))
    driver.run(frame)


def separated_waters():
    """The two waters still exchange EEQ charge beyond the 40 Bohr coordination cutoff."""
    return replace(water().doubled([25.0, 1.0, 2.0]), units="metal")


# fmt: off
METHODS = [
    Method("gfn0", water, evaluator(lambda: atv.semiempirical.GFN0()), _ISOLATED, (_SQM,)),
    Method("gfn0-br-i", bromoiodomethane, evaluator(lambda: atv.semiempirical.GFN0(electronic_temperature=300)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-eeq", separated_waters, classical(28., lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM, *_PAIRS)),
    Method("gfn0-evaluate", water, _evaluate, frozenset({FORCE, SYMMETRY}), (_SQM, *_PAIRS)),
    Method("gfn0-f-cl", chlorofluoromethane, evaluator(lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-fermi", water, evaluator(lambda: atv.semiempirical.GFN0(electronic_temperature=20000)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-neighbors", water_pair, classical(22., lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM, *_PAIRS)),
    Method("gfn0-orbitals", water, energy_only(_gfn0_gap), frozenset({SYMMETRY}), (_SQM,)),
    Method("gfn0-ps", phosphine_sulfide, evaluator(lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-silylborane", tilted_silylborane, evaluator(lambda: atv.semiempirical.GFN0()), frozenset({FORCE, SYMMETRY}), (_SQM,)),
    Method("gfn0-spin", water, evaluator(lambda: atv.semiempirical.GFN0(charge=1, multiplicity=2)), frozenset({FORCE, SYMMETRY}), (_SQM,)),
]
# fmt: on
