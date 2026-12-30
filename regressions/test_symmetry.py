"""Moving or turning a system, or renaming equal atoms, changes no physics."""

from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import CENTER_SYMMETRY, FORCE, FORCE_SYMMETRY, POLARIZABILITIES, SYMMETRY, Case, cases, claiming
from systems import water


def _rotation():
    """A turn by a general angle about a general axis."""
    matrix, upper = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
    matrix = matrix * np.sign(np.diag(upper))
    return matrix * np.linalg.det(matrix)


@claiming(SYMMETRY)
def test_energy_and_forces_follow_the_symmetry_of_space(method, baseline, check):
    system = method.system()
    start = baseline(method)
    numbers = system.numbers
    size = np.linalg.norm(start.forces)
    allowed = 1e-6 * size + 1e-7 + method.grid

    def same(state, forces, what):
        bound = 10 * method.noise + 1e-12 * abs(start.energy) + method.grid
        check(f"{what}_energy", abs(state.energy - start.energy), bound, "eV")
        check(f"{what}_forces", abs(state.forces - forces), allowed, "eV/A")

    check("net_force", abs(start.forces.sum(axis=0)), allowed, "eV/A")
    same(method(system.moved([0.37, -0.21, 0.53]), FORCE), start.forces, "translation")

    i, j = next((i, j) for i in range(len(numbers)) for j in range(len(numbers) - 1, i, -1) if numbers[i] == numbers[j])
    order = np.arange(len(numbers))
    order[[i, j]] = j, i
    same(method(system.swapped(i, j), FORCE), start.forces[order], "exchange")

    if system.cell is None:
        torque = np.cross(system.xyz, start.forces).sum(axis=0)
        check("torque", abs(torque), allowed * max(1, abs(system.xyz).max()), "eV")
        turn = _rotation()
        same(method(system.rotated(turn), FORCE), start.forces @ turn.T, "rotation")


@cases("row", POLARIZABILITIES)
def test_polarizability_follows_the_symmetry_of_space(row, check):
    system = row.system()
    alpha = row.tensor(system)
    check("reciprocity", abs(alpha - alpha.T), 1e-8, "a.u.")
    check("translation", abs(row.tensor(system.moved([0.37, -0.21, 0.53])) - alpha), 1e-5, "a.u.")
    check("exchange", abs(row.tensor(system.swapped(1, 2)) - alpha), 1e-5, "a.u.")
    turn = _rotation()
    check("rotation", abs(row.tensor(system.rotated(turn)) - turn @ alpha @ turn.T), 1e-5, "a.u.")


@dataclass(frozen=True)
class Infrared(Case):
    name: str
    basis: str
    needs: tuple[str, ...] = ("ATV_BUILD_HF", "ATV_BUILD_VIB")


@cases("row", [Infrared("rhf-ir", "STO-3G")])
def test_neutral_dipole_response_is_translation_free_and_ir_bands_survive_rotation(row, check):
    system = water()
    spectra = []
    for label, geometry in (("initial", system), ("rotated", system.rotated(_rotation()))):
        frame = geometry.frame()
        rhf = atv.scf.RHF(row.basis, tol=1e-12)
        rhf.set_convergence(1e-12, residual=1e-10)
        h, d = atv.scf.RHFHessian(rhf).run(frame, return_dipole_derivatives=True)
        check(f"{label}_neutral", abs(d.reshape(-1, 3, 3).sum(axis=0)), 1e-8, "e")
        modes = atv.vibration.Hessian().run_from_cartesian(frame, h)
        spectra.append(atv.vibration.ir_intensities(frame, modes.normal_modes, d))
    check("rotated_bands", abs(spectra[0] - spectra[1]), 1e-6, "km/mol")


@claiming(FORCE_SYMMETRY, CENTER_SYMMETRY)
def test_observables_follow_translation_and_exchange(method, check):
    """A center follows the displacement. Atom-indexed forces follow the permutation."""
    system = method.system()
    shift = np.array([0.37, -0.21, 0.53])
    last = len(system.numbers) - 1

    def evaluate(geometry):
        frame = geometry.frame()
        if CENTER_SYMMETRY in method.claims:
            return method.solve(frame, set())
        method.solve(frame, {FORCE})
        return np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])

    start = evaluate(system)
    for name, geometry, offset in (
        ("translation", system.moved(shift), shift),
        ("exchange", system.swapped(0, last), 0),
    ):
        moved = evaluate(geometry)
        if CENTER_SYMMETRY in method.claims:
            center, spread = start
            position, width = moved
            delta = position - center - offset
            delta -= system.cell @ np.rint(np.linalg.solve(system.cell, delta))
            check(f"{name}_center", np.linalg.norm(delta), method.grid, "A")
            check(f"{name}_spread", abs(width - spread), method.grid, "A^2")
        else:
            if name == "exchange":
                moved[[0, last]] = moved[[last, 0]]
            check(name, abs(moved - start), 1e-12, "eV/A")
