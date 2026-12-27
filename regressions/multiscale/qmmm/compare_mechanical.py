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


def evaluate(row, lj, charged, deck=DECK, *, budget=None, result=None):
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
    if "fixed" in deck:
        atoms.insert("fixed", np.array(deck["fixed"], np.int32))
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
    if budget is None:
        driver = av.Evaluate(units="metal")
    else:
        from atomiverse.minimizer import Minimize, LBFGS, ForceConverged

        driver = Minimize(units="metal")
        driver.set_optimizer(LBFGS())
        driver.add_criterion(ForceConverged(0.05, 0.03, 0.002, 0.001, 1e-5))
    driver.set_evaluator(coupling)
    start = perf_counter()
    status = driver.run(frame) if budget is None else driver.run(frame, budget)
    elapsed = perf_counter() - start
    if budget is not None:
        xyz = np.column_stack([frame["atoms"][k] for k in "xyz"])
        if result is None:
            np.testing.assert_array_equal(xyz, row["xyz_A"])
        else:
            result.update(status=status, xyz_A=xyz)
    assert coupling.last_n_links() == int(bool(row["scale"]))
    forces = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
    return coupling, forces, frame.meta["energy"], elapsed, rhf.iterations()


def check(row, deck=DECK, budget=None, optimized=None):
    vacuum, f0, *_ = evaluate(row, False, False, deck, budget=budget)
    neutral, fl, *_ = evaluate(row, True, False, deck, budget=budget)
    full, f, total, elapsed, it = evaluate(row, True, True, deck, budget=budget)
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
    if optimized is not None:
        _, raw, value, *_ = optimized
        assert abs(value - energy) <= tolerance
        assert np.all(abs(raw - target) <= bound)
        assert np.max(abs(raw.sum(axis=0))) <= 1e-8 * AU
        if row["case"] == "final":
            norms = np.linalg.norm(target[np.array(deck["fixed"]) == 0], axis=1)
            print(
                json.dumps(
                    dict(
                        max_mobile=float(norms.max()),
                        rms_mobile=float(np.sqrt(np.mean(norms**2))),
                    )
                )
            )
            assert norms.max() <= 0.05 and np.sqrt(np.mean(norms**2)) <= 0.03
    print(
        json.dumps(
            dict(
                case=row["case"],
                openmm=row["openmm"],
                pyscf=row["pyscf"],
                total_eV=total,
                max_error_eV_A=float(np.max(abs(f - target))),
                iterations=it,
                public_s=elapsed,
            )
        )
    )


if __name__ == "__main__":
    for row in map(json.loads, (HERE / "mechanical.jsonl").read_text().splitlines()):
        check(row)
