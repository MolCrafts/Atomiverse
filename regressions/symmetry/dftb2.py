"""Molecular DFTB2 results across periodic cell faces."""

import atomiverse as atv
import numpy as np
from catalog import cases, needs
from catalog import method as lookup_method
from methods.dftb2 import _dftb2_d4, dftb2, dftb2_3ob_charge, dftb2_3ob_spin, dftb2_gbsa, dftb2_shell_scc
from methods.gfn1 import Gfn1Dipole
from methods.gfn2 import Gfn2Matrices
from systems import System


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


@cases("row", [lookup_method("dftb2-charge-derivatives")])
def test_dftb2_charge_derivatives_follow_rigid_motion(row, check):
    method = dftb2("cluster")
    system = row.system()
    method.calc_energy(system.frame())
    response = method.charge_derivatives()
    check("fixed_total_charge", abs(response.sum(axis=2)), 1e-6, "e/A")
    check("translation", abs(response.sum(axis=0)), 1e-6, "e/A")
    turn = _rotation()
    method.calc_forces(system.rotated(turn).frame())
    check("rotation", abs(method.charge_derivatives() - turn @ response), 1e-6, "e/A")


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
