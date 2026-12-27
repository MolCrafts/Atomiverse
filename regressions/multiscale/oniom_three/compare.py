"""Replay five independent observations through public mechanical ONIOM."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np

HA = 27.211386245988
BOHR = 0.52917721092
EV = 96.48533212331002
SIGNS = np.array([1, -1, 1, -1, 1])


def evaluate(
    deck, model, region, basis, bonds, charged, three=True, *, model_diis_space=8, damping=0.0
):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(deck["xyz_A"], float).T, strict=True):
        atoms.insert(axis, values.copy())
    for key in ("type_id", "atomic_number"):
        atoms.insert(key, np.asarray(deck[key], np.uint64))
    atoms.insert("charge", np.asarray(deck["charge_e"]))
    selected = {"qm": model}
    if three:
        selected["qm_intermediate"] = region
    rows = np.arange(len(deck["xyz_A"]))
    for key, part in selected.items():
        atoms.insert(key, np.isin(rows, part["rows"]).astype(np.uint64))
    frame["atoms"] = atoms
    if bonds:
        block = molpy.Block()
        for key, values in zip(
            ("atomi", "atomj"), np.array(bonds, np.uint64).T, strict=True
        ):
            block.insert(key, values.copy())
        block.insert("type_id", np.ones(len(bonds), np.uint64))
        frame["bonds"] = block
    term = av.QmmmOniom(
        [av.LJTypeCoeff(*p) for p in deck["lj_eV_A"]], deck["cutoff_A"], charged
    )
    term.link_scale = deck["g"]
    engines = [av.RHF(basis, tol=deck["tol_Ha"])]
    engines[0].damping = damping
    term.set_engine(engines[0])
    if three:
        engines.extend(av.RHF("STO-3G", tol=deck["tol_Ha"]) for _ in range(2))
        engines[1].diis_space = model_diis_space
        term.set_middle_engines(engines[2], engines[1])
    for engine in engines:
        engine.conv_tol_grad = deck["grad_tol"]
    av.Evaluate(units="metal").set_evaluator(term).run(frame)
    assert engines[0].converged()
    for key, part in selected.items():
        np.testing.assert_array_equal(frame["atoms"][key], np.isin(rows, part["rows"]))
    assert term.last_n_links() == len(model["caps"])
    if three:
        assert term.last_n_intermediate_links() == len(region["caps"])
        assert term.last_low_intermediate_energy() == term.last_low_model_energy()
    energies = np.array(
        [
            term.last_high_energy(),
            term.last_middle_model_energy(),
            term.last_middle_intermediate_energy(),
            term.last_low_model_energy(),
            term.last_low_real_energy(),
        ]
    )
    total = frame.meta["energy"]
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(total, energies @ SIGNS, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        frame.meta["energy_electronic"], energies[:3] @ SIGNS[:3], rtol=0, atol=1e-10
    )
    return total, forces, energies, [e.iterations() for e in engines]


def check(pin):
    deck = pin["deck"]
    model, region = (deck["regions"][pin[key]] for key in ("s", "i"))
    high = pin["electronic"][0]["basis"]
    charged = pin["with_coulomb"]
    energy, forces, terms, cycles = evaluate(
        deck, model, region, high, pin["bonds"], charged
    )
    expected = []
    parts = np.zeros((5, *forces.shape))
    weights = np.zeros_like(parts)
    g = deck["g"]
    controls = []
    for j, (obs, part) in enumerate(
        zip(pin["electronic"], (model, model, region), strict=True)
    ):
        expected.append(HA * obs["energy_Ha"])
        f = -HA / BOHR * np.array(obs["gradient_Ha_Bohr"])
        rows = part["rows"]
        parts[j, rows] = f[: len(rows)]
        weights[j, rows] += abs(parts[j, rows])
        for (a, b, _), cap in zip(part["caps"], f[len(rows) :], strict=True):
            projection = np.array([1 - g, g])[:, None] * cap
            parts[j, [a, b]] += projection
            weights[j, [a, b]] += abs(projection)
            controls.append(([a, b], projection, SIGNS[j]))
    for j, (obs, rows) in enumerate(
        ((pin["low_intermediate"], region["rows"]), (pin["low_real"], slice(None))), 3
    ):
        expected.append(obs["energy_kJ_mol"] / EV)
        parts[j, rows] = np.array(obs["forces_kJ_mol_nm"]) / (10 * EV)
        weights[j] = abs(parts[j])
    expected = np.array(expected)
    ref_e = expected @ SIGNS
    ref_f = np.einsum("i,ijk->jk", SIGNS, parts)
    budget = weights.sum(axis=0) * 1e-8
    bound = 1e-8 * sum(abs(expected))
    err = abs(forces - ref_f)
    print(
        json.dumps(
            dict(
                case=pin["case"],
                charged=charged,
                pyscf=pin["pyscf"],
                openmm=pin["openmm"],
                cycles=cycles,
                energy=energy,
                terms=terms.tolist(),
                forces=forces.tolist(),
                energy_error=abs(energy - ref_e),
                energy_bound=bound,
                max_relative_force=float(
                    np.max(
                        np.divide(
                            err, abs(ref_f), out=np.zeros_like(err), where=ref_f != 0
                        )
                    )
                ),
                force_bounds=budget.tolist(),
                max_absolute_force_error=float(err.max()),
            )
        ),
        flush=True,
    )
    np.testing.assert_allclose(terms, expected, atol=0, rtol=1e-8)
    assert abs(energy - ref_e) <= bound
    assert np.all(err <= budget)
    if model == region:
        assert cycles[1] == 0 and cycles[2] > 0
        assert terms[1] == terms[2]
        # Coincident masks alone do not establish equivalent SCF solves.
        other_e, other_f, _, other_cycles = evaluate(
            deck, model, region, high, pin["bonds"], charged, model_diis_space=6
        )
        assert other_cycles[1] > 0 and other_cycles[2] > 0
        assert abs(other_e - ref_e) <= bound
        assert np.all(abs(other_f - ref_f) <= budget)
    if pin["case"] == "equal" and not charged:
        # Promote the independent middle STO-3G observation to the high
        # layer. The equal masks give it the same cap Jacobian and low model.
        two_terms = expected[[1, 3, 4]]
        two_f = parts[1] - parts[3] + parts[4]
        for damping in (0.0, 0.1):
            e, f, components, steps = evaluate(
                deck, model, region, pin["electronic"][1]["basis"],
                pin["bonds"], charged, three=False, damping=damping,
            )
            print(json.dumps(dict(case="equal_two", damping=damping, cycles=steps,
                                  energy=e, terms=components.tolist(), forces=f.tolist(),
                                  pyscf=pin["pyscf"], openmm=pin["openmm"])))
            np.testing.assert_allclose(components[[0, 3, 4]], two_terms, atol=0, rtol=1e-8)
            np.testing.assert_allclose(e, two_terms @ [1, -1, 1], atol=0, rtol=1e-8)
            np.testing.assert_allclose(f, two_f, atol=0, rtol=1e-8)
    if pin["case"] == "cut":
        # Zero classical coefficients isolate each projected quantum force,
        # including exact zeros on nonparticipants. No cap may reach L.
        vacuum = dict(
            deck, lj_eV_A=[[i, j, 0.0, sigma] for i, j, _, sigma in deck["lj_eV_A"]]
        )
        for j, part in enumerate((model, model, region)):
            _, isolated, _, _ = evaluate(
                vacuum,
                part,
                part,
                pin["electronic"][j]["basis"],
                pin["bonds"],
                False,
                False,
            )
            assert np.all(abs(isolated - parts[j]) <= weights[j] * 1e-8)
    assert abs(energy - (ref_e + 2 * expected[1])) > bound
    assert np.any(abs(forces - ref_f - 2 * parts[1]) > budget)
    for rows, projection, sign in controls:
        for wrong in (0, projection[::-1]):
            assert np.any(
                abs(forces[rows] - ref_f[rows] + sign * (projection - wrong))
                > budget[rows]
            )
    if model == region or high == "STO-3G":
        simple_e, simple_f, _, _ = evaluate(
            deck, region, region, high, pin["bonds"], charged, False
        )
        np.testing.assert_allclose(energy, simple_e, atol=1e-10, rtol=0)
        np.testing.assert_allclose(forces, simple_f, atol=0, rtol=1e-8)
        if model == region:
            np.testing.assert_allclose(energy, ref_e, atol=0, rtol=1e-8)
            np.testing.assert_allclose(forces, ref_f, atol=0, rtol=1e-8)


if __name__ == "__main__":
    for line in Path(__file__).with_name("pin.jsonl").read_text().splitlines():
        check(json.loads(line))
