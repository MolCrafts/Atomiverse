"""Restricted torsion pins through the public Frame interface."""

import gc
from math import radians

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
# pair_style zero 4, dihedral_style cosine/squared/restricted. Consecutive
# quadruplets with (type, K, degrees) = (1, 2, 120), (2, 0.7, 37).
# run 0, thermo_modify norm no. pe = edihed, gather_atoms f in tag order,
# volume * compute pressure NULL dihedral (xx yy zz xy xz yz).
_PINS = [
    pytest.param(
        [[11.125, 4.5, 3.25], [11.75, 5, 4], [0.25, 6, 4.25], [0.875, 5.75, 5.375], [1.5, 6.875, 5.625]],
        1683.6469708206012,
        [
            87946.05209535337,
            -30781.118233373505,
            -52767.63125721086,
            -120093.06293742481,
            42307.77864683652,
            70955.01128750212,
            -13258.704159059675,
            3696.0687151727634,
            10420.845887812426,
            25773.89295970555,
            -7139.037699813549,
            -15905.282244240127,
            19631.822041425563,
            -8083.691428822232,
            -12702.943673863556,
        ],
        [
            1755.6835130377876,
            -1424.571872042332,
            -331.1116409972019,
            -1091.6441592843257,
            -1933.4014743683656,
            1057.6804447435916,
        ],
        id="mixed",
    ),
    pytest.param(
        [[5.500244140625, 6, 4.25], [5, 5, 4], [5.5, 6, 4.25], [6.125, 5.75, 5.375]],
        0.6832356819836485,
        [
            -800.4285439351979,
            846.6336520750203,
            -1785.6775204298804,
            -0.07094509511671276,
            0.2519018977320684,
            -0.08404890037968471,
            800.7703703026957,
            -846.9782238817254,
            1785.5904864213876,
            -0.27088127238112336,
            0.09266990897296745,
            0.17108290887234,
        ],
        [
            -0.32924537266407317,
            -0.27506937497533646,
            0.21348049757627632,
            0.1386654132056709,
            -0.28700515765116086,
            0.04127817316149024,
        ],
        id="floor",
    ),
    pytest.param(
        [[0.5, 5.25, 3.5], [11.75, 5, 4], [0.25, 6, 4.25], [11.6162109375, 6.0068359375, 4.802734375]],
        1559.8810324778833,
        [
            -125087.63581636734,
            97290.3834127284,
            -138986.26201818604,
            93476.4353880207,
            -72885.52582660694,
            104589.23253040481,
            154107.88316857303,
            -121067.06049278741,
            176052.47563399374,
            -122496.68274022639,
            96662.20290666595,
            -141655.44614621252,
        ],
        [
            -373.068934814175,
            578.5150447429187,
            -205.4461099346081,
            -498.0881929150182,
            2738.490641278353,
            -1317.8837931554008,
        ],
        id="near_-1_-0.015625",
    ),
    pytest.param(
        [[0.5, 5.25, 3.5], [11.75, 5, 4], [0.25, 6, 4.25], [11.6337890625, 5.9931640625, 4.822265625]],
        1559.8810324778833,
        [
            125087.63581636734,
            -97290.38341273213,
            138986.26201818604,
            -94144.52392713074,
            73041.88697406677,
            -103878.50004198612,
            -158541.5616554236,
            122104.72992587615,
            -171335.7963926678,
            127598.449766187,
            -97856.23348721079,
            136228.03441646788,
        ],
        [
            -283.38943631154143,
            594.8396815863089,
            -311.45024528149224,
            -543.4579628433567,
            2740.6107239856283,
            -1292.44280067223,
        ],
        id="near_-1_0.015625",
    ),
    pytest.param(
        [[0.5, 5.25, 3.5], [11.75, 5, 4], [0.25, 6, 4.25], [1.1162109375, 6.5068359375, 3.802734375]],
        14044.928491352568,
        [
            1125788.7865472734,
            -875613.5006478354,
            1250876.4294969067,
            -1421493.8203550354,
            1097730.0960588027,
            -1547932.7435253765,
            1444091.147191979,
            -1102822.7470195238,
            1523108.6936943661,
            -1148386.113384217,
            880706.1516085565,
            -1226052.3796658963,
        ],
        [
            -2550.505072187865,
            5353.5574396138545,
            -2803.052367331489,
            -4891.121944495244,
            24665.49792241305,
            -11631.985869373893,
        ],
        id="near_1_-0.015625",
    ),
    pytest.param(
        [[0.5, 5.25, 3.5], [11.75, 5, 4], [0.25, 6, 4.25], [1.1337890625, 6.4931640625, 3.822265625]],
        14044.928491352568,
        [
            -1125788.786547199,
            875613.5006478652,
            -1250876.4294969514,
            1392523.070234064,
            -1090949.7077327166,
            1578752.6904625092,
            -1369204.4912190922,
            1085296.082855748,
            -1602775.348984601,
            1102470.207532227,
            -869959.8757708967,
            1274899.0880190432,
        ],
        [
            -3357.620604744414,
            5206.635699647013,
            -1849.015094809176,
            -4482.793991852552,
            24646.41717696283,
            -11860.954814779107,
        ],
        id="near_1_0.015625",
    ),
]


def _frame(xyz, reverse=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12, 13, 14])
    atoms = molpy.Block()
    n = len(xyz)
    for axis, values in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", np.arange(7, 7 + 3 * n, 3, dtype=np.int32))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, axis in enumerate("lkji" if reverse else "ijkl"):
        torsions.insert("atom" + axis, np.arange(i, i + n - 3, dtype=np.uint32))
    torsions.insert("type_id", np.arange(n - 3, dtype=np.uint32))
    frame["dihedrals"] = torsions
    return frame


@pytest.mark.parametrize("xyz, energy, forces, stress", _PINS)
@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_torsions(xyz, energy, forces, stress, driver_type):
    frame = _frame(xyz)
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.dihedral.CosineSquaredRestricted(K=[2, 0.7], phi0=[radians(120), radians(37)]))
    gc.collect()
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    got = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(
        [frame.meta["energy"], frame.meta["energy_dihedral"]], [energy, energy], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(got[np.argsort(frame["atoms"]["tag"])].ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


def test_coefficients_are_read_only():
    term = atv.potentials.dihedral.CosineSquaredRestricted([2], [0.7])
    for key, value in (("K", 2), ("phi0", 0.7)):
        getattr(term, key)[0] = 99
        assert getattr(term, key) == [value]
        with pytest.raises(AttributeError):
            setattr(term, key, [99])


@pytest.mark.parametrize("sign", [-1, 1])
def test_run_reflected_reversed_tuple_and_background(sign):
    # LAMMPS deck above, derivative case. Reverse the tuple, reflect in z
    # and tilt the cell while keeping the same x image. A separate bond
    # across x adds U=2(1-0.5)^2, Fx(j)=+2 and Wxx=-2.
    xyz = [[11.5, 6, 4], [11.5, 5, 4], [0.5, 5, 4], [0.5, 5.6, 4 + sign * 0.8]]
    frame = _frame(xyz, reverse=True)
    frame.box = molpy.Box.from_lengths_tilts([12, 13, 14], [1, -1, 0.5])
    bonds = molpy.Block()
    for key, index in (("atomi", 1), ("atomj", 2), ("type_id", 0)):
        bonds.insert(key, np.array([index], dtype=np.uint32))
    frame["bonds"] = bonds
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2], [0.5]))
    driver.set_evaluator(atv.potentials.dihedral.CosineSquaredRestricted([2], [radians(120)]))
    driver.run(frame)
    np.testing.assert_allclose(
        [frame.meta[k] for k in ("energy", "energy_dihedral", "energy_bond")],
        [4.28125, 3.78125, 0.5],
        rtol=1e-8,
        atol=0,
    )
    forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    expected = np.array([[0, 0, -11.171875], [2, 0, 11.171875], [-2, 8.9375, -6.703125], [0, -8.9375, 6.703125]])
    expected[:, 2] *= sign
    # The end forces are normal to their planes, so the four structural zeros are exact.
    np.testing.assert_allclose(forces, expected, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], [-2, -5.3625, 5.3625, 0, 0, -7.15 * sign], rtol=1e-8, atol=0)
