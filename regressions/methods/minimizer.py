"""Minimizers: systems, calls and rows."""

from __future__ import annotations

from collections.abc import Callable

import atomiverse as atv
import molpy
import numpy as np
from model import _HF, FORCE, SIZE, SYMMETRY, Method, rhf_sto3g
from systems import (
    System,
    chain,
    rigid_waters,
)


def _relax_free_axes(frame, want):
    # At the free minimum the envelope derivative with respect to a locked
    # coordinate equals its partial derivative. Free starting values drop out.
    frame["atoms"].insert("fixed", np.array([1, 0, 0, 0, 1], dtype=np.int32))
    axes = molpy.Block()
    for key, values in {"tag": [2, 4], "fixed_x": [0, 0], "fixed_y": [1, 0], "fixed_z": [0, 1]}.items():
        axes.insert(key, np.array(values, dtype=np.int32))
    frame["fixed_axes"] = axes
    opt = atv.minimizer.Minimize(device="cpu", units="metal")
    opt.set_optimizer(atv.minimizer.LBFGS(max_ls=40))
    opt.set_evaluator(atv.potentials.bond.Harmonic([0.0, 0.5], [0.0, 0.0]))
    opt.add_criterion(atv.minimizer.ForceConverged(1e-10, 1e-10, 1e-10, 1e-10, 1e-12))
    assert opt.run(frame, 1000).converged


def _constrained_angle(frame, want):
    driver = atv.minimizer.Minimize(device="cpu", units="metal")
    driver.set_optimizer(atv.minimizer.ProjectedGradient(angle_targets={1: np.pi / 2}))
    driver.add_criterion(atv.minimizer.DistanceConverged(force=1e-10))
    driver.set_evaluator(atv.potentials.bond.Harmonic([0, 2], [0, 1.53]))
    driver.set_evaluator(atv.potentials.angle.Harmonic([0, 1], [0, np.pi / 2 - 0.25]))
    assert driver.run(frame, 500).converged


def minimize(optimizer: Callable[[], object]):
    """Two steps on the open harmonic chain keep the final forces nonzero."""

    def solve(frame, want):
        driver = atv.minimizer.Minimize(device="cpu", units="metal")
        driver.set_optimizer(optimizer())
        driver.set_evaluator(atv.potentials.bond.Harmonic([0.0, 15.0], [0.0, 1.53]))
        result = driver.run(frame, 2)
        assert result.iterations == 2 and not result.converged and "failed" not in result.stop_reason

    return solve


def _embedded_link():
    return System(
        np.ones(3, dtype=int),
        np.array([[4.0, 4.0, 4.0], [5.45, 4.08, 4.0], [8.45, 4.0, 4.0]]),
        units="metal",
        types=np.ones(3, dtype=int),
        columns={"qm": np.array([1, 0, 0], np.uint64), "charge": [0.0, -0.2, 0.25]},
        topology={"bonds": [(0, 1)]},
    )


def _qmmm_opt_electrostatic(frame, _want):
    term = atv.scf.QmmmElectrostatic([], 6, 6)
    term.set_link_scale(0.5)
    term.set_evaluator(rhf_sto3g())
    opt = atv.minimizer.Minimize(units="metal")
    opt.set_optimizer(atv.minimizer.LBFGS())
    opt.set_neighbor(atv.neighbor.NeighborList(6, 0.3))
    opt.set_evaluator(term)
    opt.run(frame, 0)


def _cell_pressure(target):
    def solve(frame, want):
        driver = atv.minimizer.Minimize(device="cpu", units="metal")
        cell = atv.minimizer.TriclinicCellRelax if len(target) == 6 else atv.minimizer.AnisotropicCellRelax
        driver.set_optimizer(cell(target=target, alpha0=0.2))
        driver.set_evaluator(atv.potentials.bond.Harmonic([0, 2], [0, 1.05]))
        driver.add_criterion(atv.minimizer.StressConverged(stol=1e-12))
        assert driver.run(frame, 3).iterations == 3

    return solve


# fmt: off
METHODS = [
    Method("anisotropic-targets", lambda: rigid_waters(side=2), _cell_pressure((100, -50, None)), frozenset({SYMMETRY}), ("ATV_BUILD_MINIMIZER",)),
    Method("triclinic-stress-target", lambda: rigid_waters(side=2), _cell_pressure((100, -50, 20, None, 35, -70)), frozenset({SYMMETRY}), ("ATV_BUILD_MINIMIZER",)),
    Method("fixed-axes", chain, _relax_free_axes, frozenset({FORCE}), ("ATV_BUILD_MINIMIZER",)),
    # Finite optimization maps preserve independent copies. The final forces
    # differentiate the final geometry, not the input to the map.
    Method("constrained-angle", chain, _constrained_angle, frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("fletcher-reeves", chain, minimize(lambda: atv.minimizer.CG(formula=atv.minimizer.CGFormula.fletcher_reeves, line_search=atv.minimizer.LineSearchMode.armijo)), frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("lbfgs", chain, minimize(lambda: atv.minimizer.LBFGS(line_search=atv.minimizer.LineSearchMode.armijo)), frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("polak-ribiere", chain, minimize(lambda: atv.minimizer.CG(c2=0.25)), frozenset({SIZE}), ("ATV_BUILD_MINIMIZER",)),
    Method("qmmm-opt-electrostatic", _embedded_link, _qmmm_opt_electrostatic, frozenset({FORCE}), ("ATV_BUILD_MINIMIZER", _HF)),
]
# fmt: on
