"""Compile and evaluate two Martini 3 DPPC lipids and four water beads.

Parameters from Marrink lab martini_v3.0.0.itp [nonbond_params],
martini_v3.0.0_phospholipids_v1.itp (DPPC), and martini_v3.0.0_solvents_v1.itp (W).
See Souza et al., Nat. Methods 18, 382–388 (2021), doi:10.1038/s41592-021-01098-3.
"""

import atomiverse as atv
import molpy
import numpy as np

# Upper triangle in nm and kJ/mol. No combination rule for unlike beads.
BEADS = ["Q1", "Q5", "SN4a", "N4a", "C1", "W"]
SIGMA = [
    [0.47, 0.47, 0.43, 0.47, 0.485, 0.465],
    [0.47, 0.43, 0.47, 0.62, 0.465],
    [0.41, 0.43, 0.43, 0.425],
    [0.47, 0.47, 0.465],
    [0.47, 0.47],
    [0.47],
]
EPSILON = [
    [3.98, 3.79, 4.236, 4.726, 2.578, 5.22],
    [6.45, 4.386, 4.887, 2.046, 6.34],
    [2.6, 2.93, 2.16, 3],
    [3.39, 2.79, 3.5],
    [3.39, 2.06],
    [4.65],
]
PAIRS = {(a, b): (SIGMA[i][j], EPSILON[i][j]) for i, a in enumerate(BEADS) for j, b in enumerate(BEADS[i:])}
BONDS = {
    "head": (0.4, 7000),
    "neck": (0.42, 1350),
    "link": (0.312, 2500),
    "sn1": (0.47, 5000),
    "sn2": (0.47, 3600),
    "tail": (0.47, 3800),
}
ANGLES = {"branch": (108, 21.5), "neck": (139.1, 31.2), "tail": (180, 35)}
LIPID = np.array(
    [
        [-0.09, -0.065, 0.755],
        [0.07, -0.13, 0.395],
        [0, 0, 0],
        [0.054, 0.311, -0.012],
        [-0.04, -0.083, -0.46],
        [-0.075, -0.06, -0.934],
        [-0.061, -0.105, -1.397],
        [-0.012, -0.09, -1.87],
        [0.092, 0.397, -0.47],
        [0.067, 0.415, -0.939],
        [0.093, 0.388, -1.405],
        [0.119, 0.425, -1.869],
    ]
)


def hydrated_dppc(xyz, box, lipids):
    """Coordinates in nm, with all DPPC molecules before W beads."""
    frame = molpy.Frame()
    frame.box = molpy.Box.ortho((10 * box).tolist())
    frame.meta["units_style"] = "real"
    names = np.array((BEADS[:4] + ["C1"] * 8) * lipids + ["W"] * (len(xyz) - 12 * lipids))
    atoms = molpy.Block()
    for key, col in zip("xyz", (10 * xyz).T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("type", names)
    atoms.insert("mass", np.where(names == "SN4a", 54.0, 72.0))
    atoms.insert("charge", np.select([names == "Q1", names == "Q5"], [1.0, -1.0]))
    frame["atoms"] = atoms

    bonds = [(1, 2, "head"), (2, 3, "neck"), (3, 4, "link"), (3, 5, "sn1"), (4, 9, "sn2")]
    bonds += [(i, i + 1, "tail") for i in (5, 6, 7, 9, 10, 11)]
    angles = [(2, 3, 4, "branch"), (2, 3, 5, "neck")]
    angles += [(i, j, j + 1, "tail") for i, j in [(3, 5), (5, 6), (6, 7), (4, 9), (9, 10), (10, 11)]]
    for name, rows in (("bonds", bonds), ("angles", angles)):
        block = molpy.Block()
        for key, indices in zip(
            ("atomi", "atomj", "atomk")[: len(rows[0]) - 1], list(zip(*rows, strict=True))[:-1], strict=True
        ):
            endpoints = np.arange(lipids)[:, None] * 12 + np.array(indices) - 1
            block.insert(key, endpoints.ravel().astype(np.uint64))
        block.insert("type", np.array([r[-1] for r in rows] * lipids))
        frame[name] = block
    return frame


def fragment():
    """A distorted periodic fragment, with one lipid crossing a cell face."""
    box = np.array([3.7, 3.4, 4.5])
    xyz = (
        np.vstack(
            [
                LIPID + np.array([0.09, 0.35, 2.18]),
                LIPID * [-1, 1, 1] + [-0.77, 0.53, 2.24],
                [[0.54, 0.30, 3.17], [0.30, 3.28, 2.50], [2.88, 1.04, 3.08], [2.85, 0.24, 3.49]],
            ]
        )
        % box
    )
    return hydrated_dppc(xyz, box, 2)


if __name__ == "__main__":
    model = atv.forcefield.compile_martini3(fragment(), pairs=PAIRS, bonds=BONDS, angles=ANGLES)
    driver = atv.Evaluate(units=model.units)
    driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
    for evaluator in model.evaluators:
        driver.set_evaluator(evaluator)
    driver.run(model.frame)
    print(model.frame.meta["energy"], "kcal/mol")
