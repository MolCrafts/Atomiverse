"""Compare public ONIOM energies and forces with independent term observations."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

EV = 96.48533212331002  # kJ/mol per eV
HA = 27.211386245988  # eV
BOHR = 0.52917721092  # Å


def reference(pin, all_qm):
    deck = pin["deck"]
    model = pin["low_model"]
    full = model if all_qm else pin["low_real"]
    rows = np.arange(len(deck["model_rows"])) if all_qm else deck["model_rows"]
    high_e = pin["energy_Ha"] * HA
    high_f = -np.asarray(pin["gradient_Ha_Bohr"]) * HA / BOHR
    model_f = np.asarray(model["forces_kJ_mol_nm"]) / (10 * EV)
    full_f = np.asarray(full["forces_kJ_mol_nm"]) / (10 * EV)
    forces = full_f.copy()
    forces[rows] += high_f - model_f
    terms = np.array([high_e, full["energy_kJ_mol"] / EV, model["energy_kJ_mol"] / EV])
    total = terms[0] + (terms[1] - terms[2])
    if all_qm:
        np.testing.assert_allclose(forces, high_f, atol=0, rtol=1e-14)
    else:
        # A reversed model sign must be observable in both channels.
        wrong = full_f.copy()
        wrong[rows] += high_f + model_f
        assert not np.allclose(forces, wrong, atol=0, rtol=1e-8)
        assert not np.isclose(total, total + 2 * terms[2], atol=0, rtol=1e-8)
    return total, terms, forces


def check(pin, all_qm):
    total, terms, forces = reference(pin, all_qm)
    deck = pin["deck"]
    rows = deck["model_rows"]
    selected = rows if all_qm else np.arange(len(deck["xyz_A"]))
    mask = np.isin(selected, rows).astype(np.uint64)
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.asarray(deck["xyz_A"])[selected].T, strict=True):
        atoms.insert(axis, values.copy())
    for key in ("type_id", "atomic_number"):
        atoms.insert(key, np.asarray(deck[key], np.uint64)[selected])
    atoms.insert("charge", np.asarray(deck["charge_e"])[selected])
    atoms.insert("qm", mask.copy())
    frame["atoms"] = atoms
    term = av.QmmmOniom(
        [av.LJTypeCoeff(*p) for p in deck["lj_eV_A"]],
        deck["cutoff_A"],
        pin["with_coulomb"],
    ).set_engine(av.RHF(deck["basis"].upper(), tol=deck["tol_Ha"]))
    av.Evaluate(device="cpu", units="metal").set_evaluator(term).run(frame)
    measured = [
        term.last_high_energy(),
        term.last_low_real_energy(),
        term.last_low_model_energy(),
    ]
    energy = frame.meta["energy"]
    force = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_array_equal(frame["atoms"]["qm"], mask)
    np.testing.assert_allclose(measured, terms, atol=0, rtol=1e-8)
    np.testing.assert_allclose(energy, total, atol=0, rtol=1e-8)
    np.testing.assert_allclose(force, forces, atol=0, rtol=1e-8)
    np.testing.assert_allclose(
        energy, measured[0] + measured[1] - measured[2], atol=1e-10, rtol=0
    )
    print(
        json.dumps(
            dict(
                pyscf=pin["pyscf"],
                openmm=pin["openmm"],
                all_qm=all_qm,
                charged=pin["with_coulomb"],
                energy_eV=energy,
                max_relative_error=max(
                    abs(energy / total - 1),
                    np.max(np.abs(measured / terms - 1)),
                    np.max(np.abs(force / forces - 1)),
                ),
                terms_eV=measured,
                forces_eV_A=force.tolist(),
            )
        )
    )


if __name__ == "__main__":
    for line in Path(__file__).with_name("pin.jsonl").read_text().splitlines():
        for all_qm in (False, True):
            check(json.loads(line), all_qm)
