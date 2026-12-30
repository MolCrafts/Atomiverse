"""Energy, forces and virial of single terms against LAMMPS 22 Jul 2025 (run 0).

A row holds the printed energy, the forces atom by atom and the extensive virial
(xx, yy, zz, xy, xz, yz) of a few atoms away from every symmetry.
"""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.potentials import dihedral, pair

NEAR = [[4, 4, 4], [4.75, 4.5, 4.25]]
FAR = [[4, 4, 4], [5.25, 4.5, 4.25]]
THREE_TORSIONS = [
    [4, 4, 4], [5.125, 4.5, 4.375], [5.75, 5.625, 5.25], [6.25, 6.25, 6.125],
    [2, 8, 2], [3, 8.5, 2.125], [3.5, 9.125, 3.25], [4.5, 9.5, 2.75],
    [7, 2, 7], [8, 2.5, 7.125], [8.5, 3.125, 8.25], [9.5, 3.5, 7.75],
]  # fmt: skip
TERSOFF = "\n".join(
    f"{i} {j} {k} 1 1 0.4 2 1 -0.3 1 1 1 5 {3 if (i, j, k) == ('Si', 'Si', 'C') else 2} 0.3 2 30"
    for i in ("Si", "C") for j in ("Si", "C") for k in ("Si", "C")
)  # fmt: skip

ROWS = {
    "lj-expand": (
        "lj", 12, NEAR, None, lambda: atv.potentials.pair.LJExpand(1, 1, -0.25, 2.5, True),
        [-0.8914501583442818,
         1.6334571969253726, 1.088971464616915, 0.5444857323084575,
         -1.6334571969253726, -1.088971464616915, -0.5444857323084575,
         -1.2250928976940294, -0.5444857323084573, -0.13612143307711433,
         -0.8167285984626859, -0.40836429923134293, -0.27224286615422866],
    ),
    "mie-cut": (
        "lj", 12, NEAR, None, lambda: pair.MieCut(1.2, 0.93, 13.5, 5.25, 3, shift=False),
        [-0.16245889295030436,
         -22.68714986013284, -15.124766573421894, -7.562383286710947,
         22.68714986013284, 15.124766573421894, 7.562383286710947,
         17.01536239509963, 7.56238328671094, 1.890595821677735,
         11.343574930066422, 5.671787465033211, 3.78119164335547],
    ),
    "sdk": (
        "lj", 12, FAR, None, lambda: pair.SDK(1, 1, 3, shift=False),
        [-0.625160605237127,
         1.702963631422762, 0.6811854525691048, 0.3405927262845524,
         -1.702963631422762, -0.6811854525691048, -0.3405927262845524,
         -2.128704539278452, -0.3405927262845525, -0.08514818157113813,
         -0.8514818157113808, -0.4257409078556904, -0.17029636314227625],
    ),
    "tersoff": (
        "metal", 11, [[3, 3, 3], [4.8, 3.4, 3.3], [3.7, 5.5, 3.8]], [14, 14, 6],
        lambda: atv.potentials.Tersoff(TERSOFF, {14: "Si", 6: "C"}),
        [0.19624390611622386,
         -1.1610059496993537, -0.3166846463378896, -0.21060537283562222,
         1.1498648289095152, 0.24192680100170866, 0.1876805311998087,
         0.011141120789838557, 0.07475784533618089, 0.022924841635813525,
         2.0775554765900144, 0.28366533374113545, 0.07464403266859336,
         0.4877987335384021, 0.3538723453047251, 0.13238431656945734],
    ),
    "multi-harmonic": (
        "lj", 12, THREE_TORSIONS, None,
        lambda: dihedral.MultiHarmonic(
            [[0.5, -1.3, 0.8, 0.4, -0.2], [-0.7, 0.2, -0.6, 1.1, 0.3], [0] * 5]),
        [-1.6125993508334344,
         0.024318039148969905, -1.1672658791505572, 1.4834003880871651,
         -3.203621672337795, 2.7262273337384606, -1.21684823456531,
         7.48028278363683, -2.634206242199907, -1.9562225340550001,
         -4.300979150448005, 1.075244787612004, 1.689670380533145,
         0.1095623470996192, -0.24033030976690406, 0.08482246227067236,
         -0.1557494562917796, 0.3444044505339071, -0.12211382527804726,
         -0.04912887731994697, 0.07438983397906851, -0.019492628957284652,
         0.09531598651210738, -0.17846397474607156, 0.05678399196465955,
         0.0, 0.0, 0.0,
         0.0, 0.0, 0.0,
         0.0, 0.0, 0.0,
         0.0, 0.0, 0.0,
         -0.18193540451501033, -0.5099758782043118, 0.6919112827193249,
         0.8862748633702703, -0.9999781310849731, 0.016662488808566783],
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", ROWS)
def test_term_matches_reference(name):
    units, box, xyz, numbers, term, expected = ROWS[name]
    n = len(xyz)
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(float(box))
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    if numbers:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint64))
    frame["atoms"] = atoms
    driver = atv.Evaluate(units=units)
    if name == "multi-harmonic":
        torsions = molpy.Block()
        for i, key in enumerate("ijkl"):
            torsions.insert("atom" + key, np.arange(i, n, 4, dtype=np.uint64))
        torsions.insert("type_id", np.arange(3, dtype=np.uint64))
        frame["dihedrals"] = torsions
    else:
        driver.set_neighbor(atv.neighbor.NeighborList(3.3, 0.3))
    driver.set_evaluator(term()).run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    actual = [frame.meta["energy"], *forces.ravel(), *frame.meta["stress"]]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-13)
