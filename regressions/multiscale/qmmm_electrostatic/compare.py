"""Replay OpenMM nuclear couplings and the PySCF embedded water gradients."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
DECK = HERE.parents[2] / "tools/openmm_oracle/inputs/qmmm_electrostatic.json"


def geometry(xyz, species, charge, mask):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("atomic_number", np.asarray(species, np.uint64))
    atoms.insert("type_id", np.ones(len(mask), np.uint64))
    atoms.insert("qm", np.asarray(mask, np.uint64))
    atoms.insert("charge", np.asarray(charge, dtype=float))
    frame["atoms"] = atoms
    return frame


def evaluate(frame, cutoff, engine):
    term = av.QmmmElectrostatic([], 10, cutoff)
    term.set_engine(engine)
    av.Evaluate(units="metal").set_evaluator(term).run(frame)
    energy = frame.meta["energy"]
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    np.testing.assert_allclose(energy, term.last_qm_energy(), rtol=1e-12)
    assert term.last_n_links() == term.last_vdw_energy() == 0
    residual = np.linalg.norm(term.last_force_residual())
    net = np.linalg.norm(forces.sum(axis=0))
    assert residual <= 1e-9 and net <= 1e-9
    return energy, forces, residual, net


def main():
    deck = json.loads(DECK.read_text())
    kj = deck["kJ_mol_per_eV"]
    pins = (HERE / "openmm.jsonl").read_text().splitlines()
    for case, line in zip(deck["cases"], pins, strict=True):
        pin = json.loads(line)
        assert case["id"] == pin["case"]
        frame = geometry(
            case["xyz_A"], case["atomic_number"], case["charge_e"], case["qm"]
        )
        energy, forces, residual, net = evaluate(
            frame, case["cutoff_A"], av.NuclearSiteEngine()
        )
        got = np.r_[energy, forces.ravel()]
        want = np.r_[
            pin["energy_kJ_mol"] / kj, np.ravel(pin["forces_kJ_mol_per_nm"]) / (10 * kj)
        ]
        np.testing.assert_allclose(got, want, atol=0, rtol=1e-8)
        nz = want != 0
        error = np.max(abs((got[nz] - want[nz]) / want[nz]))
        if case["id"] == "repulsion":
            k = deck["hartree_eV"] / deck["bohr_per_A"]
            np.testing.assert_allclose(
                [energy, forces[0, 0]], [k / 4, -k / 8], rtol=1e-8, atol=0
            )
            frame["atoms"].insert("charge", -np.array(case["charge_e"]))
            wrong, reverse, _, _ = evaluate(
                frame, case["cutoff_A"], av.NuclearSiteEngine()
            )
            assert not np.isclose(wrong, want[0], rtol=1e-8, atol=0)
            np.testing.assert_allclose(reverse, -forces, atol=0, rtol=1e-8)
        print(
            json.dumps(
                {
                    "case": case["id"],
                    "openmm": pin["full_version"],
                    "max_relative": error,
                    "energy": energy,
                    "forces": forces.tolist(),
                    "residual": residual,
                    "net": net,
                }
            )
        )

    frame = geometry(
        [
            [0, 0, 0.1173],
            [0, 0.7572, -0.4692],
            [0, -0.7572, -0.4692],
            [0, 0, 3],
            [0, 0, -3],
        ],
        [8, 1, 1, 1, 1],
        [0, 0, 0, 0.5, -0.5],
        [1, 1, 1, 0, 0],
    )
    energy, forces, residual, net = evaluate(
        frame, 20, av.RHF("STO-3G", tol=1e-12, max_iter=200)
    )
    # PySCF pins in ../qmmm/qmmm_es_h2o_pyscf.cpp, gradients in Ha/Bohr.
    want = np.array(
        [
            [0, 0, -6.3053441384e-2],
            [0, -1.7882928801e-2, 3.1195488026e-2],
            [0, 1.7882928801e-2, 3.1195488026e-2],
            [0, 0, 4.053776692103e-3],
            [0, 0, -3.391311764744e-3],
        ]
    )
    gradient = -forces / (deck["hartree_eV"] * deck["bohr_per_A"])
    np.testing.assert_allclose(gradient, want, rtol=0, atol=1e-5)
    analytic = HERE.parents[1] / "scf/embedding/pyscf_point_charge.jsonl"
    pin = json.loads(analytic.read_text().splitlines()[0])
    assert pin["case"] == "axial" and pin["converged"]
    energy_error = abs(energy / deck["hartree_eV"] - pin["energy_ha"])
    assert energy_error <= 1e-8
    error = -gradient - np.asarray(pin["forces_ha_bohr"])
    assert np.max(abs(error)) <= 1e-5
    assert (
        np.linalg.norm(error.sum(axis=0)) * deck["hartree_eV"] * deck["bohr_per_A"]
        <= 1e-9
    )
    print(
        json.dumps(
            {
                "case": "water",
                "analytic_pyscf": pin["pyscf"],
                "energy_error_ha": energy_error,
                "analytic_force_error_au": np.max(abs(error)),
                "pyscf": "2.14.0",
                "max_abs_au": np.max(abs(gradient - want)),
                "energy": energy,
                "forces": forces.tolist(),
                "residual": residual,
                "net": net,
            }
        )
    )


if __name__ == "__main__":
    main()
