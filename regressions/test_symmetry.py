"""Moving or turning a system, or renaming equal atoms, changes no physics."""

from dataclasses import dataclass
from pathlib import Path

import atomiverse as atv
import numpy as np
from catalog import (
    CHARGE_FITS,
    POLARIZABILITIES,
    ChargeFit,
    Gfn1Wiberg,
    Gfn2Multipoles,
    Gfn2Wiberg,
    GpwBerry,
    OrbitalTransfer,
    cases,
    claiming,
    needs,
)
from catalog import method as lookup_method
from methods.dftb2 import _dftb2_d4, dftb2_3ob_charge, dftb2_3ob_spin, dftb2_gbsa, dftb2_shell_scc
from methods.gpw import CENTER_SYMMETRY
from methods.pw import silicon_pw
from model import FORCE, FORCE_SYMMETRY, SYMMETRY, Case
from systems import System, hydrogen_cell, silicon_cell, water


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
    has_forces = start.forces is not None
    allowed = 1e-6 * np.linalg.norm(start.forces) + 1e-7 + method.grid if has_forces else None

    def same(state, what, forces):
        bound = 10 * method.noise + 1e-12 * abs(start.energy) + method.grid
        check(f"{what}_energy", abs(state.energy - start.energy), bound, "eV")
        if has_forces:
            check(f"{what}_forces", abs(state.forces - forces()), allowed, "eV/A")

    if has_forces:
        check("net_force", abs(start.forces.sum(axis=0)), allowed, "eV/A")
    same(method(system.moved([0.37, -0.21, 0.53]), FORCE), "translation", lambda: start.forces)

    i, j = next((i, j) for i in range(len(numbers)) for j in range(len(numbers) - 1, i, -1) if numbers[i] == numbers[j])
    order = np.arange(len(numbers))
    order[[i, j]] = j, i
    same(method(system.swapped(i, j), FORCE), "exchange", lambda: start.forces[order])

    if system.cell is None:
        if has_forces:
            torque = np.cross(system.xyz, start.forces).sum(axis=0)
            check("torque", abs(torque), allowed * max(1, abs(system.xyz).max()), "eV")
        turn = _rotation()
        same(method(system.rotated(turn), FORCE), "rotation", lambda: start.forces @ turn.T)


@cases("row", [Gfn2Wiberg()])
def test_bond_orders_follow_both_atom_indices(row, check):
    system = water()
    start = row.orders(system)
    moved = system.rotated(_rotation()).moved([0.37, -0.21, 0.53])
    check("rigid_motion", abs(row.orders(moved) - start), 1e-7, "1")
    order = [1, 0, 2]
    check("exchange", abs(row.orders(system.swapped(0, 1)) - start[np.ix_(order, order)]), 1e-7, "1")


@dataclass(frozen=True)
class NddoDipole(Case):
    method: str
    needs = ("ATV_BUILD_SEMIEMPIRICAL",)

    @property
    def name(self):
        return f"{self.method.lower()}-dipole"


@cases("row", [NddoDipole(name) for name in ("AM1", "RM1", "MNDO", "PM3")])
def test_neutral_nddo_dipole_follows_rigid_motion(row, check):
    def solve(geometry):
        method = getattr(atv.semiempirical, row.method)()
        method.set_convergence(1e-11, 1e-12)
        return method.calc_energy(geometry.frame())

    system = water()
    start = solve(system)
    moved = solve(system.moved([0.37, -0.21, 0.53]))
    turn = _rotation()
    rotated = solve(system.rotated(turn))
    # Six AO populations and three s-p terms enter two solves. Allow 1e-8 D
    # for a 1e-11 density residual amplified by lengths up to 2 Å and 4.81 D/(e Å).
    check("translation", abs(moved.dipole_debye - start.dipole_debye), 1e-8, "D")
    check("rotation", abs(rotated.dipole_debye - turn @ start.dipole_debye), 1e-8, "D")
    check("norm", abs(rotated.dipole_norm_debye - start.dipole_norm_debye), 1e-8, "D")


@cases("row", [Gfn2Multipoles()])
def test_charged_molecular_moments_follow_rotation_and_translation(row, check):
    system = water()
    dipole, quad = row.moments(system)
    turn = _rotation()
    rotated_dipole, rotated_quad = row.moments(system.rotated(turn))
    # A 2e-9 SCC residual enters each atomic moment with up to two factors of length.
    check("rotation_dipole", abs(rotated_dipole - turn @ dipole), 1e-7, "e Bohr")
    check("rotation_quadrupole", abs(rotated_quad - turn @ quad @ turn.T), 1e-6, "e Bohr²")
    shift = np.array([0.37, -0.21, 0.53])
    moved_dipole, moved_quad = row.moments(system.moved(shift))
    delta = shift * 1.8897261245650618  # Bohr, net charge +1 e
    check("translation_dipole", abs(moved_dipole - dipole - delta), 1e-7, "e Bohr")
    cross = np.outer(delta, dipole)
    change = cross + cross.T + np.outer(delta, delta)
    expected = quad + 1.5 * change - 0.5 * np.trace(change) * np.eye(3)
    check("translation_quadrupole", abs(moved_quad - expected), 1e-6, "e Bohr²")


def _molecular_results(method, system, cutoff=None):
    frame = system.frame()
    if cutoff is None:
        method.calc_forces(frame)
    else:
        driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(cutoff, 0.1))
        driver.set_evaluator(method).run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], np.arange(1, len(system.numbers) + 1))
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return frame.meta["energy"], atoms["charge"][order], forces[order]


def _check_molecular_translation(check, name, result, reference):
    energy, charges, forces = result
    check(f"{name}_energy", abs(energy - reference[0]), 1e-9, "eV")
    check(f"{name}_charges", abs(charges - reference[1]), 1e-9, "e")
    check(f"{name}_forces", abs(forces - reference[2]), 1e-8, "eV/A")


@cases("row", [lookup_method("dftb2-cm5")])
def test_dftb2_cm5_follows_atoms_across_cell_faces(row, check):
    system = row.system()
    method = dftb2_3ob_charge()
    method.calc_energy(system.frame())
    reference = method.last_cm5_charges()
    check("net_charge", abs(reference.sum() + 1), 1e-9, "e")

    # Translate across x = 16 Å, then swap C and H while retaining their tags.
    moved = system.moved([15.5, 8.0, 8.0]).swapped(0, 3)
    images = np.floor(moved.xyz / 16).astype(np.int32)
    columns = {"i" + axis: col for axis, col in zip("xyz", images.T, strict=True)}
    frame = System(moved.numbers, moved.xyz - 16 * images, 16 * np.eye(3), "metal", columns=columns).frame()
    frame["atoms"]["tag"][:] = [4, 2, 3, 1]
    method.calc_forces(frame)
    order = np.argsort(frame["atoms"]["tag"])
    charges = method.last_cm5_charges()[order]
    check("wrapped_charge", abs(charges.sum() + 1), 1e-9, "e")
    check("cm5_by_tag", abs(charges - reference), 1e-9, "e")


@needs("ATV_BUILD_EVALUATE", "ATV_BUILD_NEIGHBOR")
@cases("row", [lookup_method("dftb2-shell-scc")])
def test_dftb2_shell_scc_across_cell_faces(row, check):
    """The image list represents the same isolated CO, including every displaced +U probe."""

    def co(x):
        return System(np.array([6, 8]), np.array([[x, 8.0, 8.0], [x + 1.14, 8.0, 8.0]]), 16 * np.eye(3), "metal")

    def evaluate(x, u, cutoff=None):
        method = dftb2_shell_scc()
        if u:
            values = [0.0] * 96
            values[8] = u
            method.set_spin(u_eff=values)
        result = _molecular_results(method, co(x), cutoff)
        if u:
            assert method.last_e_u() > 0
        return result

    for u in (0.0, 2.0):
        reference = evaluate(3.0, u)
        for x in (3.0, -0.32, 15.68):
            name = f"U{u}_x{x}"
            if x != 3.0:
                _check_molecular_translation(check, f"{name}_direct", evaluate(x, u), reference)
            _check_molecular_translation(check, f"{name}_mounted", evaluate(x, u, 2.0), reference)


@needs("ATV_BUILD_EVALUATE", "ATV_BUILD_NEIGHBOR")
@cases("row", [lookup_method(name) for name in ("dftb2-3ob-spin", "dftb2-d4", "dftb2-gbsa")])
def test_dftb2_molecular_partners_across_cell_faces(row, check):
    method = {"dftb2-3ob-spin": dftb2_3ob_spin, "dftb2-d4": _dftb2_d4, "dftb2-gbsa": dftb2_gbsa}[row.name]
    system = row.system()
    center = System(system.numbers, system.xyz + 8.0, 16 * np.eye(3), "metal")
    shifted = center.moved([-8.0, 0.0, 0.0])
    reference = _molecular_results(method(), center)
    wrapped = _molecular_results(method(), shifted, 4.0)
    _check_molecular_translation(check, "wrapped", wrapped, reference)
    if row.name == "dftb2-gbsa":
        # The solvent and shell charge loop share the projected list.
        direct, mounted = method(), method()
        direct.set_shell_resolved_scc(True)
        mounted.set_shell_resolved_scc(True)
        _check_molecular_translation(
            check, "shell_gbsa", _molecular_results(mounted, shifted, 4.0), _molecular_results(direct, center)
        )


@cases("row", [OrbitalTransfer()])
def test_orbital_projection_is_translation_invariant(row, check):
    a = water()
    b = a.moved(np.array([[0.012, -0.018, 0.033], [0.016, 0.031, -0.022], [0.028, 0.019, 0.059]]))
    source, target = a.frame(), b.frame()
    mf = atv.scf.RHF(row.source, tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, residual=1e-8)
    mf.calc_energy(source)
    c = mf.occupied_coefficients()
    transfer = atv.scf.OrbitalProjection(row.source, row.target)
    t = transfer.cross_overlap(source, target)
    reverse = atv.scf.OrbitalProjection(row.target, row.source).cross_overlap(target, source)
    s = atv.scf.OrbitalProjection(row.target, row.target).cross_overlap(target, target)
    y, rank, columns = transfer.project(source, target, c)
    check("reciprocity", abs(t - reverse.T), 1e-12, "1")
    check("rank", abs(rank - len(s)) + abs(columns - c.shape[1]), 0, "count")
    check("normal_equations", abs(s @ y - t @ c), 1e-10, "1")
    shift = [0.37, -0.21, 0.53]
    moved_a, moved_b = a.moved(shift).frame(), b.moved(shift).frame()
    shifted, _, _ = transfer.project(moved_a, moved_b, c)
    check("translated_overlap", abs(transfer.cross_overlap(moved_a, moved_b) - t), 1e-12, "1")
    check("translated_coefficients", abs(shifted - y), 1e-10, "1")


@cases("row", [Gfn1Wiberg()])
def test_thermal_bond_orders_transform_with_both_atom_indices(row, check):
    system = water()
    orders = row.orders(system)
    check("reciprocity", abs(orders - orders.T), 0, "1")
    check("diagonal", abs(orders.diagonal()), 0, "1")
    order = [2, 1, 0]
    transformed = system.swapped(0, 2).rotated(_rotation()).moved([0.37, -0.21, 0.53])
    check("permutation_and_rigid_motion", abs(row.orders(transformed) - orders[np.ix_(order, order)]), 1e-7, "1")


@cases("row", [lookup_method("projected-bands")])
def test_projected_bands_follow_translated_site_permutation(row, check):
    half = 2.18
    system = System(np.array([14, 6]), np.array([[0.0] * 3, [half / 2] * 3]), (1 - np.eye(3)) * half)
    # Translate by exact FFT-grid steps to avoid aliasing the sampled XC potential.
    shift = np.array([1, 2, 3]) * half / 16
    data = Path(__file__).resolve().parents[1] / "tests/data/pw"
    providers = [atv.pw.UpfPseudopotential(str(data / name)) for name in ("Si_no_f.upf", "C.pbe-hgh.UPF")]
    pw = atv.pw.PW(potentials=providers, ecut_ry=20, xc="PBE", rounded_pw92=True)
    pw.set_grid([32] * 3)
    pw.set_mixing(0.4)
    pw.set_convergence(1e-9)
    pw.set_max_iter(100)
    projection = atv.pw.ProjectedBands()
    original = projection.compute(pw, system.frame())
    moved = projection.compute(pw, system.swapped(0, 1).moved(shift).frame())
    assert moved.atomic_numbers == [6] * 4 + [14] * 4
    check("site_populations", abs(moved.populations - original.populations[:, ::-1]), 1e-4, "e")
    # The Gamma valence triplet can rotate. Sum its weights at fixed site and harmonic.
    for result in (original, moved):
        assert np.ptp(result.eigenvalues_ha[0, 0, 1:]) < 5e-7
    expected = np.add.reduceat(original.weights[0, 0], [0, 1], axis=0).reshape(2, 2, 4)
    actual = np.add.reduceat(moved.weights[0, 0], [0, 1], axis=0).reshape(2, 2, 4)
    check("orbital_weights", abs(actual - expected[:, ::-1]), 1e-4, "1")


@cases("row", [*POLARIZABILITIES, *CHARGE_FITS])
def test_molecular_properties_follow_the_symmetry_of_space(row, check):
    system = row.system()
    shift = np.array([0.37, -0.21, 0.53])
    turn = _rotation()
    moved = system.moved(shift)
    rotated = system.rotated(turn)
    if isinstance(row, ChargeFit):
        bound, unit = 1e-10, "e"
        probes = row.probes
        start = row.charges(system, probes)
        translation = row.charges(moved, probes + shift) - start
        turned = probes @ turn.T
        rotation = np.stack([row.charges(rotated, turned), row.charges(rotated.moved(shift), turned + shift)]) - start
        permuted = system
        for i in range(len(system.numbers) - 1, 0, -1):
            permuted = permuted.swapped(i - 1, i)
        exchange = row.charges(permuted, probes) - np.roll(start, 1, axis=-1)
    else:
        bound, unit = 1e-5, "a.u."
        alpha = row.tensor(system)
        check("reciprocity", abs(alpha - alpha.T), 1e-8, unit)
        translation = row.tensor(moved) - alpha
        rotation = row.tensor(rotated) - turn @ alpha @ turn.T
        exchange = row.tensor(system.swapped(1, 2)) - alpha
    check("translation", abs(translation), bound, unit)
    check("exchange", abs(exchange), bound, unit)
    check("rotation", abs(rotation), bound, unit)


class Berry(Case):
    name = "berry"
    needs = ("ATV_BUILD_PW",)


@cases("row", [Berry()])
def test_neutral_crystal_polarization_survives_translation_and_exchange(row, check):
    system = silicon_cell()
    # Keep the distorted Si pair inside the insulating regime.
    system.xyz[1] = system.cell @ [0.25, 0.25, 0.255]
    method = silicon_pw(system.volume)
    berry = atv.pw.BerryPolarization()
    berry.set_strings(2, 4)

    def polarization(geometry):
        result = berry.compute(method, geometry.frame())
        assert result.scf_converged
        return np.asarray(result.p_frac)

    initial = polarization(system)
    for label, geometry in (("translation", system.moved([0.37, -0.21, 0.53])), ("exchange", system.swapped(0, 1))):
        delta = polarization(geometry) - initial
        # Restricted Si has even ionic valence and a quantum of 2 e.
        check(label, abs(delta - 2 * np.rint(delta / 2)), 1e-4, "e")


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


@cases("row", [GpwBerry()])
def test_neutral_polarization_is_translation_invariant_modulo_the_quantum(row, check):
    system = hydrogen_cell()
    initial = row.polarization(system)
    # One H crosses the top face, shifting the branch of the ionic term.
    translated = row.polarization(system.moved([0.0, 0.0, 2.8]))
    delta = (translated.p_frac[2] - initial.p_frac[2]) / initial.quantum
    check("translation", abs(delta - round(delta)), 1e-5, "quantum")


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


@claiming(CENTER_SYMMETRY)
def test_centers_follow_translation_and_exchange(method, check):
    """The two starting gauges agree modulo lattice translations and preserve the spread."""
    system = method.system()
    shift = np.array([0.37, -0.21, 0.53])
    centers, spreads = method.solve(system.frame(), set())
    for name, (positions, widths), offset in (
        ("gauge", (centers[:1], spreads[:1]), 0),
        ("translation", method.solve(system.moved(shift).frame(), set()), shift),
        ("exchange", method.solve(system.swapped(0, len(system.numbers) - 1).frame(), set()), 0),
    ):
        delta = (positions - centers - offset).T
        delta -= system.cell @ np.rint(np.linalg.solve(system.cell, delta))
        check(f"{name}_center", np.linalg.norm(delta, axis=0), method.grid, "A")
        check(f"{name}_spread", abs(widths - spreads), method.grid, "A^2")
