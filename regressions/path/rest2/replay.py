"""Check the public REST2 operations against the OpenMM pin."""

import json
from pathlib import Path
import molpy
import numpy as np
from atomiverse.path import REST2

HERE = Path(__file__).parent
DATA = json.loads((HERE / "input.json").read_text())


def model(d, **ladder):
    return REST2(
        *(
            d[k]
            for k in (
                "temperature",
                "epsilon",
                "sigma",
                "cutoff",
                "coulomb",
                "spring",
                "length",
            )
        ),
        **ladder,
    )


def frame(d, xyz, mask, bonds, reverse=False):
    n = len(mask)
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(float(d["box"]))
    atoms = molpy.Block()
    columns = dict(
        tag=np.asarray(d["tags"][:n], np.int32),
        mass=np.full(n, 20.0),
        charge=np.asarray(d["charges"][:n]),
        solute=np.asarray(mask, np.uint64),
    )
    columns.update(zip("xyz", np.asarray(xyz[:n], float).T))
    for key, v in columns.items():
        atoms.insert(key, (v[::-1] if reverse else v).copy())
    f["atoms"] = atoms
    if len(bonds):
        block = molpy.Block()
        for key, col in zip(("atomi", "atomj"), np.asarray(bonds).T):
            block.insert(
                key, np.asarray(n - 1 - col if reverse else col, np.uint64).copy()
            )
        block.insert("type_id", np.ones(len(bonds), np.uint64))
        f["bonds"] = block
    return f


def replay(reverse_rows):
    h = model(DATA)
    errors = []

    def check(actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0, equal_nan=False)
        errors.extend(
            (
                np.abs(np.asarray(actual) - expected)
                / np.where(np.asarray(expected) == 0, 1, np.abs(expected))
            ).flatten()
        )

    records = [
        json.loads(line) for line in (HERE / "openmm.jsonl").read_text().splitlines()
    ]
    for r in records:
        _, mask, bonds = next(c for c in DATA["cases"] if c[0] == r["case"])
        i, j = r["slots"]
        li, lj = [r["lambdas"][s] for s in (i, j)]
        for u, accepted in zip(r["draws"], r["accept"]):
            x = frame(DATA, DATA["x"], mask, bonds)
            y = frame(DATA, DATA["y"], mask, bonds, reverse_rows)
            result = h.attempt(x, y, li, lj, u)
            check([result.ui_x, result.uj_y, result.ui_y, result.uj_x], r["energies"])
            check(result.components_x, r["states"]["x"][i]["components"])
            check(result.components_y, r["states"]["y"][j]["components"])
            check(result.probability, r["probability"])
            assert result.accepted == accepted
            for f, s, key in zip((x, y), (i, j), "yx" if accepted else "xy"):
                state = r["states"][key][s]
                check(f.meta["energy"], state["energy"])
                check([f.meta["energy_pair"], f.meta["energy_bond"]], state["groups"])
                a = f["atoms"]
                order = [list(a["tag"]).index(t) for t in r["tags"]]
                force = np.array([a["f" + k] for k in "xyz"]).T[order]
                check(force, state["forces"])
                pos = np.array([a[k] for k in "xyz"]).T[order]
                check(pos, DATA[key][: len(mask)])
                # All pair displacements of this deck share one compact image.
                delta = pos - pos[0]
                delta -= DATA["box"] * np.rint(delta / DATA["box"])
                vir = delta.T @ state["forces"]
                check(f.meta["stress"], vir[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
        # Draw zero swaps x and y. The second trial is the opposite slot
        # record with the two energies of each pair listed in reverse order.
        reverse = next(
            row
            for row in records
            if row["case"] == r["case"] and row["slots"] == [j, i]
        )
        x = frame(DATA, DATA["x"], mask, bonds)
        y = frame(DATA, DATA["y"], mask, bonds, reverse_rows)
        ladder = model(DATA, replicas=[y], lambdas=[li, lj])
        first, second = ladder.run(x, 2, draws=r["draws"])
        assert first.accepted == r["accept"][0]
        assert second.accepted == reverse["accept"][1]
        check([first.ui_x, first.uj_y, first.ui_y, first.uj_x], r["energies"])
        check([second.uj_y, second.ui_x, second.uj_x, second.ui_y], reverse["energies"])
        check(
            [first.probability, second.probability],
            [r["probability"], reverse["probability"]],
        )
        print(r["version"], r["case"], li, lj, "max relative error", max(errors))


if __name__ == "__main__":
    for reverse_rows in (False, True):
        replay(reverse_rows)
