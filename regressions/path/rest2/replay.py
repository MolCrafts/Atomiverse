"""Check the public REST2 operations against the OpenMM pin."""

import json
from pathlib import Path
import molpy
import numpy as np
from atomiverse.path import Rest2

HERE = Path(__file__).parent
DATA = json.loads((HERE / "input.json").read_text())


def model(d):
    return Rest2(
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
        )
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


def replay():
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

    for line in (HERE / "openmm.jsonl").read_text().splitlines():
        r = json.loads(line)
        _, mask, bonds = next(c for c in DATA["cases"] if c[0] == r["case"])
        i, j = r["slots"]
        li, lj = [r["lambdas"][s] for s in (i, j)]
        for u, accepted in zip(r["draws"], r["accept"]):
            x = frame(DATA, DATA["x"], mask, bonds)
            y = frame(DATA, DATA["y"], mask, bonds, True)
            result = h.attempt(x, y, li, lj, u)
            check([result.ui_x, result.uj_y, result.ui_y, result.uj_x], r["energies"])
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
        print(r["version"], r["case"], li, lj, "max relative error", max(errors))


if __name__ == "__main__":
    replay()
