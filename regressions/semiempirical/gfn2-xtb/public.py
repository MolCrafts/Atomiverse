"""Check GFN2 charges and every signed force component via the public Python Frame path."""

import json
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np

HARTREE_EV = 27.211386245988
ANGSTROM_BOHR = 1.8897261245650618
SPECIES = {
    "H": (1, 1.008),
    "C": (6, 12.011),
    "N": (7, 14.007),
    "O": (8, 15.999),
    "F": (9, 18.998403163),
}
ENERGY_TOL_EV = {
    "h2o_gfn2": 5e-4,
    "h2o_gfn2_offeq_grad": 1e-2,
    "h2o_gfn2_rotated_grad": 5e-4,
    "formamide_gfn2_grad": 5e-4,
    "gly24_gfn2_grad": 5e-4,
    "gly53_gfn2_grad": 5e-4,
}


def molecule(symbols, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(max(20.0, 2 * np.ptp(xyz, axis=0).max() + 10.0))
    atoms = molpy.Block()
    numbers, masses = zip(*(SPECIES[s] for s in symbols))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.array(masses))
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    return frame


def check(pin):
    frame = molecule(pin["atoms"], np.asarray(pin["xyz_bohr"]) / ANGSTROM_BOHR)
    method = atv.GFN2()
    if "tblite" in pin:
        method.max_scc = pin["settings"]["max-iter"]
    if "etemp_K" in pin:
        method.scc_tol = pin["wf_tol_e"]
        method.max_scc = pin["max_iterations"]
        atv.single_point(frame, method)
        assert 0 <= method.last_scc_residual < method.scc_tol
        energy_only = frame.meta["energy"]
        assert abs(energy_only - pin["energy_Eh"] * HARTREE_EV) <= ENERGY_TOL_EV[pin["case"]]
    method.with_forces = True
    atv.single_point(frame, method)
    if "etemp_K" in pin:
        assert abs(energy_only - frame.meta["energy"]) <= pin["scf_tol_Eh"] * HARTREE_EV
    check_result(pin, frame, method)


def check_result(pin, frame, method):
    name = pin["case"]
    if "tblite" in pin:
        energy_tol, charge_tol, force_tol = 1e-6, 1e-6, 1e-5
        oracle = "tblite"
    else:
        energy_tol, charge_tol, force_tol = ENERGY_TOL_EV[name], 1e-5, 1e-3
        oracle = "xtb"
    if not 0 <= method.last_scc_residual < method.scc_tol:
        raise ValueError(f"{name}: SCC did not converge")

    forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    reference = -np.array(pin["gradient_Eh_bohr"]) * HARTREE_EV * ANGSTROM_BOHR
    if reference.shape != (len(pin["atoms"]), 3) or forces.shape != reference.shape:
        raise ValueError(f"{name}: incomplete force vector")
    delta = np.abs(forces - reference)
    de = abs(frame.meta["energy"] - pin["energy_Eh"] * HARTREE_EV)
    if not de <= energy_tol or not np.all(delta <= force_tol):
        raise AssertionError(f"{name}: dE={de} eV, max |dF|={delta.max()} eV/Å")
    q = np.asarray(pin["charges_e"])
    if q.shape != (len(pin["atoms"]),):
        raise ValueError(f"{name}: incomplete Mulliken charges")
    errors = {}
    for source, values in (
        ("frame", frame["atoms"]["charge"]),
        ("method", method.last_mulliken_dq),
    ):
        actual = np.asarray(values)
        if actual.shape != q.shape:
            raise ValueError(f"{name}: incomplete {source} charges")
        errors[source] = float(np.max(np.abs(actual - q)))
    print(
        json.dumps(
            {
                "case": name,
                oracle: pin[oracle],
                "iterations": method.last_scc_iterations,
                "residual": method.last_scc_residual,
                "abs_dE_eV": de,
                "max_dq_e": errors,
                "max_dF_eV_A": delta.max(),
            },
            allow_nan=False,
        )
    )
    if not all(error <= charge_tol for error in errors.values()):
        raise AssertionError(f"{name}: maximum charge errors {errors} e")


def check_invariants():
    method = atv.GFN2()
    method.with_forces = True

    def water(xyz):
        frame = molecule("OHH", xyz)
        atv.single_point(frame, method)
        assert 0 <= method.last_scc_residual < method.scc_tol
        assert method.last_scc_iterations > 0
        assert len(method.last_mulliken_dq) == 3
        assert np.isfinite(method.last_energy) and abs(method.last_energy) > 1
        return method.last_energy, np.column_stack(
            [frame["atoms"]["f" + k] for k in "xyz"]
        )

    xyz = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    initial, _ = water(xyz)
    stretched = xyz.copy()
    stretched[1, 0] = 1.10
    energy, force = water(stretched)
    assert energy != initial
    assert abs(water(xyz)[0] - initial) <= 1e-10
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-10, rtol=0)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, -0.8], [0.0, 0.8, 0.6]])
    rotated, transformed = water(stretched @ rotation.T + [1.25, -0.5, 0.75])
    assert abs(rotated - energy) <= 1e-8
    np.testing.assert_allclose(transformed, force @ rotation.T, atol=1e-6, rtol=0)

    method.with_forces = False
    assert abs(force[0, 0]) + abs(force[1, 1]) > 1e-3
    for atom, axis in ((0, 0), (1, 1)):
        step = np.zeros_like(stretched)
        step[atom, axis] = 1e-4
        fd = (water(stretched - step)[0] - water(stretched + step)[0]) / 2e-4
        assert abs(fd - force[atom, axis]) <= 1e-4
    method.scc_tol = 1e-3
    water(stretched)
    assert abs(sum(method.last_mulliken_dq)) <= 1e-12
    h2 = molecule("HH", np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]))
    method.scc_tol = 1e-8
    atv.single_point(h2, method)
    assert method.last_scc_residual < method.scc_tol
    for charge in (2, -2):
        charged = atv.GFN2(charge=charge)
        atv.single_point(h2, charged)
        assert len(charged.last_mulliken_dq) == 2
        assert abs(sum(charged.last_mulliken_dq) - charge) <= 1e-12


if __name__ == "__main__":
    check_invariants()
    fluorine = {
        "hf_stretched",
        "hf_oblique",
        "ch3f",
        "cf4",
        "carbamoyl_fluoride",
        "fluoro_gly53",
    }
    for filename, pending in (
        ("xtb.jsonl", set(ENERGY_TOL_EV)),
        ("tblite-fluorine.jsonl", fluorine),
        ("tblite-f.jsonl", {"hf_gfn2_grad", "ch3f_gfn2_grad", "difluoroalkane_gfn2_grad"}),
    ):
        for line in Path(__file__).with_name(filename).read_text().splitlines():
            pin = json.loads(line)
            pending.remove(pin["case"])
            check(pin)
        if pending:
            raise ValueError(f"{filename}: missing cases: {pending}")
