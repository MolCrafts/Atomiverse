"""Oriented point-to-plane impropers through both public drivers."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), lj, full, newton on, mass 1,
# periodic [0,32)^3, pair_style zero 5. distharm and sqdistharm use K and
# target below. create_bonds single/improper takes each row incremented by one.
# run 0 pre yes post no, norm no. pe = eimp, gather_atoms f in ID order,
# pressure NULL improper times volume/nktv2p in xx yy zz xy xz yz order.
_TILT = [[0.375, 4.625, 5.125], [31.625, 4, 4], [0.875, 4.25, 4.375], [31.875, 5.5, 4.75]]
_FLAT = [[0.125, 4.25, 4], [31.625, 4, 4], [0.625, 4, 4], [31.625, 5, 4]]
_TARGET = {"distance": [0.375, -0.25], "squared_distance": [0.140625, 0.0625]}
_FORWARD = (0, 0, 1, 2, 3)
_REVERSE = (0, 0, 1, 3, 2)
_BOTH = [_FORWARD, (1, 0, 1, 3, 2)]
_PINS = [
    (
        "distance",
        _TILT,
        [_FORWARD],
        0.09250320386956533,
        [
            0.1483472232002678,
            0.33378125220060256,
            -0.7170115788012944,
            0.011484042768394598,
            0.025839096228887803,
            -0.055506206713907144,
            -0.08784592471311588,
            -0.19765333060451068,
            0.42458863611339337,
            -0.07198534125554652,
            -0.1619670178249797,
            0.3479291494018082,
        ],
        [
            -0.016543323805080626,
            -0.0837505767632206,
            -0.3864704255575775,
            -0.03722247856143135,
            0.07995939839122296,
            0.17990864638025167,
        ],
    ),
    (
        "distance",
        _TILT,
        [_REVERSE],
        1.6803940406430613,
        [
            0.6322758591693333,
            1.4226206831309998,
            -3.055999985985111,
            0.04894653807116911,
            0.11012971066012955,
            -0.23657493401064805,
            -0.37441117079439656,
            -0.8424251342873916,
            1.8096539921729156,
            -0.3068112264461058,
            -0.6903252595037377,
            1.4829209278228432,
        ],
        [
            -0.07050987572752221,
            -0.3569562458705796,
            -1.647189041301274,
            -0.15864722038692414,
            0.34079773268302216,
            0.7667948985367995,
        ],
    ),
    (
        "distance",
        _TILT,
        _BOTH,
        0.3759169667247555,
        [
            0.4427783607368404,
            0.9962513116578908,
            -2.140095410228062,
            0.03427691817835371,
            0.07712306590129542,
            -0.16567177119537502,
            -0.26219752350453934,
            -0.5899444278852131,
            1.2672880302719394,
            -0.21485775541065472,
            -0.4834299496739732,
            1.0384791511514975,
        ],
        [
            -0.049377572680707596,
            -0.24997396169608133,
            -1.153514961790969,
            -0.11109953853159148,
            0.2386582679567522,
            0.5369811029026925,
        ],
    ),
    (
        "distance",
        _FLAT,
        [_FORWARD],
        0.24609375,
        [0.0, 0.0, 1.3125, 0.0, 0.0, -0.328125, 0.0, 0.0, -0.65625, 0.0, 0.0, -0.328125],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
    (
        "squared_distance",
        _TILT,
        [_FORWARD],
        0.0888239042987473,
        [
            0.17586819000812662,
            0.3957034275182849,
            -0.8500295850392786,
            0.01361453064023277,
            0.030632693940523426,
            -0.0658035647611242,
            -0.10414285785470628,
            -0.2343214301730887,
            0.5033571462977461,
            -0.0853398627936531,
            -0.19201469128571963,
            0.41247600350265673,
        ],
        [
            -0.019612395510701167,
            -0.09928775227292355,
            -0.45816735068054104,
            -0.044127889899077094,
            0.09479324496838784,
            0.2132848011788725,
        ],
    ),
    (
        "squared_distance",
        _TILT,
        [_REVERSE],
        0.0888239042987472,
        [
            0.1758681900081265,
            0.39570342751828463,
            -0.8500295850392781,
            0.013614530640232658,
            0.030632693940523342,
            -0.06580356476112417,
            -0.10414285785470609,
            -0.23432143017308857,
            0.5033571462977458,
            -0.08533986279365308,
            -0.1920146912857194,
            0.41247600350265656,
        ],
        [
            -0.019612395510701,
            -0.09928775227292336,
            -0.4581673506805408,
            -0.04412788989907708,
            0.09479324496838773,
            0.21328480117887244,
        ],
    ),
    (
        "squared_distance",
        _TILT,
        _BOTH,
        0.2959632204352352,
        [
            0.4803952349887358,
            1.0808892787246553,
            -2.321910302445556,
            0.03718896319950604,
            0.08367516719888785,
            -0.17974665546427707,
            -0.28447289227914563,
            -0.6400640076280766,
            1.374952312682535,
            -0.2331113059090962,
            -0.5245004382954668,
            1.1267046452272984,
        ],
        [
            -0.05357251558465424,
            -0.27121086014730966,
            -1.2515134890748263,
            -0.12053816006547075,
            0.258933825325826,
            0.5826011069831087,
        ],
    ),
    (
        "squared_distance",
        _FLAT,
        [_FORWARD],
        0.03460693359375,
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
]


# A rigid translation followed by removing the periodic split leaves all
# observables unchanged. The axis-aligned equilibrium has d = 3/8 exactly.
_UNWRAPPED = [[(x + 8) % 32, y + 1, z + 2] for x, y, z in _TILT]
_EQ = [[0.125, 4.25, 4.375], *_FLAT[1:]]
for _law, _xyz, _rows, *_expected in _PINS.copy():
    if _rows == _BOTH:
        _PINS.append((_law, _UNWRAPPED, _BOTH, *_expected))
        _PINS.append((_law, _EQ, [_FORWARD], 0.0, [0.0] * 12, [0.0] * 6))


@pytest.mark.parametrize("use_md", [False, True])
@pytest.mark.parametrize("law,xyz,rows,energy,forces,stress", _PINS)
def test_run_ordered_distance(law, xyz, rows, energy, forces, stress, use_md):
    order = [2, 0, 3, 1]
    tags = np.array([31, 12, 87, 5], dtype=np.int32)
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(32.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(xyz, dtype=float)[order].T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("tag", tags[order])
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    block = molpy.Block()
    types, *ends = np.asarray(rows, dtype=np.uint32).T
    block.insert("type_id", types.copy())
    inverse = np.argsort(order).astype(np.uint32)
    for name, end in zip(("atomi", "atomj", "atomk", "atoml"), ends, strict=True):
        block.insert(name, inverse[end])
    frame["impropers"] = block
    driver = atv.md.MD(dt=0.001, units="lj") if use_md else atv.Evaluate(units="lj")
    driver.set_evaluator(atv.potentials.improper.DistanceHarmonic(K=[1.75, 2.25], target=_TARGET[law], coordinate=law))
    if use_md:
        driver.run(frame, 0)
    else:
        driver.run(frame)
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    by_tag = np.argsort(np.asarray(frame["atoms"]["tag"]))
    np.testing.assert_allclose(actual[by_tag], np.asarray(forces).reshape(4, 3)[np.argsort(tags)], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


def test_read_only_coefficients():
    term = atv.potentials.improper.DistanceHarmonic([2.0], [-0.5])
    assert term.coordinate == "distance"
    for key, expected in (("K", [2.0]), ("target", [-0.5])):
        getattr(term, key)[0] = 9
        assert getattr(term, key) == expected
        with pytest.raises(AttributeError):
            setattr(term, key, [9])
    with pytest.raises(AttributeError):
        term.coordinate = "squared_distance"
    assert atv.potentials.improper.DistanceHarmonic([2.0], [0.25], "squared_distance").coordinate == "squared_distance"


def test_reject_unknown_coordinate():
    with pytest.raises(ValueError, match="coordinate"):
        atv.potentials.improper.DistanceHarmonic([2], [0.5], "absolute")
