"""Moving or turning a system, or renaming equal atoms, changes no physics."""

from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import FORCE, FORCE_SYMMETRY, POLARIZABILITIES, SYMMETRY, Case, RespTwoStage, cases, claiming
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


@claiming(FORCE_SYMMETRY)
def test_predicted_forces_follow_translation_and_exchange(method, check):
    """Independent Cartesian force fits need neither an energy nor a vanishing resultant."""

    def forces(system):
        frame = system.frame()
        method.solve(frame, {FORCE})
        return np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])

    system = method.system()
    start = forces(system)
    check("translation", abs(forces(system.moved([0.37, -0.21, 0.53])) - start), 1e-12, "eV/A")
    last = len(start) - 1
    start[[0, last]] = start[[last, 0]]
    check("exchange", abs(forces(system.swapped(0, last)) - start), 1e-12, "eV/A")


@cases("row", [RespTwoStage()])
def test_resp_charges_follow_sites_and_probes(row, check):
    xyz = water().xyz
    probes = np.array([[3.0, 0.4, 0.0], [-1.0, -2.0, 0.3], [0.5, 2.5, -0.1], [0.2, 0.0, 2.9]])
    values = [0.2, 0.7, 0.65, -0.6]
    start = row.charges(xyz, probes, values, np.arange(3))
    turn = _rotation()
    shift = np.array([0.37, -0.21, 0.53])
    moved = row.charges(xyz @ turn.T + shift, probes @ turn.T + shift, values, np.arange(3))
    order = np.array([2, 0, 1])
    swapped = row.charges(xyz, probes, values, order)
    check("rigid_motion", abs(moved - start), 1e-10, "e")
    check("permutation", abs(swapped - start[:, order]), 1e-10, "e")
    check("total", abs(start.sum(axis=1)), 1e-10, "e")
    check("equivalent", abs(start[1, 1] - start[1, 2]), 1e-10, "e")
    check("frozen", abs(start[1, 0] - round(start[0, 0], 6)), 1e-10, "e")
