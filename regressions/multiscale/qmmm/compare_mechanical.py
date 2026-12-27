"""Replay the external mechanical observations through public Evaluate."""

import json
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

HERE = Path(__file__).resolve().parent
DECK = json.loads(
    (HERE.parents[2] / "tools/openmm_oracle/inputs/qmmm_mechanical.json").read_text()
)
EV = 96.48533212331002
HA = 27.211386245988
AU = HA * 1.8897261245650618


def evaluate(row, lj, charged, deck=DECK):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(row["xyz_A"]).T):
        atoms.insert(axis, values.copy())
    atoms.insert("atomic_number", np.array(deck["atomic_number"], np.uint64))
    atoms.insert("type_id", np.array(deck["types"], np.uint64))
    atoms.insert(
        "qm", (np.arange(len(deck["types"])) < row["qm_count"]).astype(np.uint64)
    )
    atoms.insert("charge", np.array(deck["charges_e"]) * charged)
    frame["atoms"] = atoms
    if row["scale"]:
        bonds = molpy.Block()
        for key, value in dict(atomi=0, atomj=row["qm_count"], type_id=1).items():
            bonds.insert(key, np.array([value], np.uint64))
        frame["bonds"] = bonds
    coeffs = [av.LJTypeCoeff(*p) for p in deck["lj_eV_A"]] if lj else []
    coupling = av.QmmmMechanical(coeffs, deck["cutoff_A"])
    if row["scale"]:
        coupling.link_scale = row["scale"]
    rhf = av.RHF("STO-3G", tol=1e-12)
    coupling.set_engine(rhf)
    driver = av.Evaluate(units="metal").set_evaluator(coupling)
    start = perf_counter()
    driver.run(frame)
    elapsed = perf_counter() - start
    assert coupling.last_n_links() == int(bool(row["scale"]))
    forces = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
    return (
        coupling,
        forces,
        frame.meta["energy"],
        elapsed,
        rhf.iterations(),
        np.array(frame.meta["stress"]),
    )


def check(row):
    vacuum, f0, *_, w0 = evaluate(row, False, False)
    neutral, fl, *_, wl = evaluate(row, True, False)
    full, f, total, elapsed, it, w = evaluate(row, True, True)
    eq = full.last_qm_energy()
    np.testing.assert_allclose(eq, row["energy_Ha"] * HA, atol=1e-8 * HA, rtol=0)
    assert eq == vacuum.last_qm_energy() == neutral.last_qm_energy()
    qm = -np.array(row["gradient_Ha_Bohr"]) * AU
    weights = np.zeros((len(f), 3))
    weights[:3] = np.eye(3)
    if g := row["scale"]:
        weights[0, 2] = 1 - g
        weights[2, 2] = g
        link = f0[2] / g
        np.testing.assert_allclose(link, qm[2], rtol=0, atol=1e-6 * AU)
        np.testing.assert_allclose(
            f0[0] - (1 - g) * link, qm[0], rtol=0, atol=1e-6 * AU
        )
    target = weights @ qm
    bound = weights.sum(axis=1)[:, None] * 1e-6 * AU
    assert np.all(abs(f0 - target) <= bound)
    xyz = np.array(row["xyz_A"])
    dr = xyz - xyz[0]
    voigt = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])

    def check_virial(actual):
        expected = (dr.T @ target)[voigt]
        limit = (abs(dr).T @ np.broadcast_to(bound, target.shape))[voigt]
        assert np.all(abs(actual - expected) <= limit), (actual, expected, limit)

    check_virial(w0)
    energy = row["energy_Ha"] * HA
    tolerance = 1e-8 * HA
    for key, observed, measured in [
        ("lj", neutral.last_mm_energy(), fl - f0),
        ("coul", full.last_coul_energy(), f - fl),
    ]:
        ref = row[key]
        e = ref["energy_kJ_mol"] / EV
        force = np.array(ref["forces_kJ_mol_nm"]) / (10 * EV)
        np.testing.assert_allclose(observed, e, atol=0, rtol=1e-8)
        np.testing.assert_allclose(measured, force, atol=0, rtol=1e-8)
        target += force
        bound = bound + abs(force) * 1e-8
        check_virial(wl if key == "lj" else w)
        energy += e
        tolerance += abs(e) * 1e-8
    np.testing.assert_allclose(
        full.last_mm_energy() - full.last_coul_energy(),
        row["lj"]["energy_kJ_mol"] / EV,
        rtol=1e-8,
        atol=0,
    )
    assert np.max(abs(f0.sum(axis=0))) <= 1e-8 * AU
    assert abs(total - energy) <= tolerance
    assert np.all(abs(f - target) <= bound)
    assert np.max(abs(f.sum(axis=0))) <= 1e-8 * AU
    print(
        json.dumps(
            dict(
                case=row["case"],
                openmm=row["openmm"],
                pyscf=row["pyscf"],
                total_eV=total,
                max_error_eV_A=float(np.max(abs(f - target))),
                virial_eV=w.tolist(),
                iterations=it,
                public_s=elapsed,
            )
        )
    )


if __name__ == "__main__":
    for row in map(json.loads, (HERE / "mechanical.jsonl").read_text().splitlines()):
        check(row)
