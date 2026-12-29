"""DFTB+ 26.1 results.tag for neutral periodic 3ob-3-1, atomic SCC at 0 K.

Coordinates and lattice vectors below in Å times 1.8897261245650618 for
Bohr input. H(s), O/C(sp), ThirdOrderFull, Damping exponent 4, HubbardDerivs
H -0.1857, C -0.1492, O -0.1575. SCCTolerance 1e-10, MaxSCCIterations 200,
EwaldTolerance 1e-13. mermin_energy (total energy at 0 K), gross_atomic_charges,
forces converted with 27.211386245988 eV/Ha. Full and folded runs agree.
"""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

se = atv.semiempirical
PINS = {
    "water-gamma": [
        -110.76916997819,
        [-0.72150359726, 0.36305743068, 0.35844616658],
        [
            [0.69155314927, 2.0957816644, 0.22236204568],
            [-0.91807109135, -0.31287140994, -0.01004653215],
            [0.22651794208, -1.78291025446, -0.21231551353],
        ],
    ],
    "water-full": [
        -110.78092599859,
        [-0.72082673093, 0.36247089566, 0.35835583527],
        [
            [0.6506009088, 2.09419663372, 0.22174196768],
            [-0.86578178914, -0.30791716503, -0.00875660123],
            [0.21518088035, -1.78627946869, -0.21298536645],
        ],
    ],
    "water-even": [
        -110.7809311497,
        [-0.72082628563, 0.36247051575, 0.35835576988],
        [
            [0.65056539824, 2.09419703513, 0.22174182405],
            [-0.86574073087, -0.30791750683, -0.00875642983],
            [0.21517533263, -1.7862795283, -0.21298539423],
        ],
    ],
    "water-weighted": [
        -110.77799091,
        [-0.72099560648, 0.36261724355, 0.35837836292],
        [
            [0.66081156035, 2.09459313469, 0.22189688465],
            [-0.87882255992, -0.30915590824, -0.00907895569],
            [0.21801099956, -1.78543722645, -0.21281792896],
        ],
    ],
    "diamond-gamma": [
        -361.37614755108,
        [
            0.00024381672,
            0.00047938757,
            0.00015200252,
            0.00016723558,
            0.00567132687,
            0.00457622225,
            0.00065578512,
            -0.01194577663,
        ],
        [
            [-0.27997053289, -0.01793492808, 0.0169503859],
            [-1.99637134168, 1.18915580144, -0.94643200293],
            [0.02335270039, -0.01794393416, -0.14704935177],
            [0.02334076634, 0.1763123898, 0.01696307027],
            [0.6157299302, -0.48413523078, -0.10856063886],
            [0.55697935453, 0.01133455463, 0.38713218395],
            [0.3079634771, -0.23755958695, 0.19938451096],
            [0.74897564601, -0.61922906591, 0.58161184248],
        ],
    ],
    "diamond-full": [
        -368.52517480398,
        [
            0.000262961,
            0.00039020872,
            0.00028017913,
            0.00027913801,
            0.00599585242,
            0.00480708515,
            0.00075150196,
            -0.01276692639,
        ],
        [
            [-0.15814938027, -0.05300611667, 0.04582572148],
            [-1.55696330602, 1.10065483356, -0.87588329255],
            [0.25369919719, -0.12972538599, -0.10863116213],
            [0.2536631253, 0.13204775113, 0.10845403925],
            [0.34583413629, -0.31752659906, -0.02601685115],
            [0.3128434471, -0.05477719289, 0.23701365215],
            [0.17863588356, -0.25858365989, 0.22903886565],
            [0.37043689686, -0.41908363019, 0.3901990273],
        ],
    ],
    "diamond-even": [
        -368.92798690049,
        [
            0.00029337415,
            0.00031067193,
            0.00030973338,
            0.00030582145,
            0.00609718651,
            0.00490206189,
            0.0007127529,
            -0.01293160221,
        ],
        [
            [-0.10959276667, -0.06931675243, 0.05971341077],
            [-1.42012313287, 1.06669055489, -0.84785121399],
            [0.34414680228, -0.15405391833, -0.10572101997],
            [0.34409103803, 0.12922457257, 0.12872219865],
            [0.25145786546, -0.27957219493, -0.00118274224],
            [0.22468313776, -0.07473665526, 0.20394820711],
            [0.11754239858, -0.25558753767, 0.22726520019],
            [0.24779465742, -0.36264806884, 0.33510595948],
        ],
    ],
    "diamond-weighted": [
        -367.04002740711,
        [
            0.00028061774,
            0.0003522575,
            0.00026999578,
            0.00027091218,
            0.00599021373,
            0.00482030804,
            0.00069836978,
            -0.01268267476,
        ],
        [
            [-0.15217780072, -0.0564668859, 0.04902008301],
            [-1.56417329739, 1.09729913642, -0.87249013699],
            [0.26394055734, -0.12002194046, -0.11604867393],
            [0.26389580566, 0.14099053817, 0.10077974689],
            [0.3425288587, -0.330715246, -0.02802969398],
            [0.30775970832, -0.05321644703, 0.24974596808],
            [0.16514589627, -0.25108229853, 0.22029645075],
            [0.37308027181, -0.42678685667, 0.39672625617],
        ],
    ],
}
WATER = [[0.25, 0.35, 0.45], [1.23, 0.37, 0.42], [-0.01, 1.31, 0.57]]
CELL = [[4.8, 0, 0], [0.41, 4.9, 0], [-0.27, 0.31, 5.1]]
DIAMOND = [
    [0, 0, 0],
    [0.037, 1.7605000000000002, 1.8025],
    [1.7835, 0, 1.7835],
    [1.7835, 1.7835, 0],
    [0.89175, 0.89175, 0.89175],
    [0.89175, 2.67525, 2.67525],
    [2.67525, 0.89175, 2.67525],
    [2.67525, 2.67525, 0.89175],
]


def crystal(system="water", shift=None):
    water = system == "water"
    xyz = np.array(WATER if water else DIAMOND)
    if shift is not None:
        xyz += shift
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1] if water else [6] * 8, dtype=np.uint32))
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.array(CELL).T.tolist())) if water else molpy.Box.cube(3.567)
    return frame


def model():
    method = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_max_iter(200)
    method.set_convergence(1e-10)
    return method


@pytest.mark.parametrize("system", ["water", "diamond"])
@pytest.mark.parametrize("mesh", ["gamma", "full", "folded", "even", "weighted"])
def test_calc_forces_at_weighted_k_points(system, mesh):
    frame = crystal(system)
    method = model()
    method.set_k_points(
        {
            "gamma": se.KPointList([[0, 0, 0]], [7]),
            "full": se.MonkhorstPack((3, 1, 1), time_reversal=False),
            "folded": se.MonkhorstPack((3, 1, 1)),
            "even": se.MonkhorstPack((2, 1, 1), time_reversal=False),
            "weighted": se.KPointList([[0, 0, 0], [0.25, 0, 0]], [1, 3]),
        }[mesh]
    )
    energy, charges, forces = PINS[system + "-" + ("full" if mesh == "folded" else mesh)]
    actual = method.calc_forces(frame)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-5, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-5, rtol=0)
    np.testing.assert_allclose(actual, forces, atol=1e-4, rtol=0)
    assert abs(sum(frame["atoms"]["charge"])) < 1e-9
    np.testing.assert_allclose(actual.sum(axis=0), 0.0, atol=1e-9)
    if mesh != "gamma":
        assert abs(frame.meta["energy"] - PINS[system + "-gamma"][0]) > 1e-3


@pytest.mark.parametrize("shift", [np.array([CELL[1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), [4.75, -0.8, 5.03]])
def test_calc_energy_preserves_forces_across_cell_boundaries(shift):
    method = model()
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    frame = crystal(shift=shift)
    energy, charges, forces = PINS["water-full"]
    np.testing.assert_allclose(method.calc_forces(frame), forces, atol=1e-4, rtol=0)
    frame["atoms"]["fx"] = np.full(3, 42.0)
    method.calc_energy(frame)
    np.testing.assert_array_equal(frame["atoms"]["fx"], 42.0)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-5, rel=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-5, rtol=0)


def test_set_k_points_preserves_explicit_list_on_error():
    method = model()
    method.set_k_points(se.KPointList([[0.25, 0, 0], [-0.25, 0, 0]], [1, 2]))
    with pytest.raises(AttributeError):
        method.k_points = se.MonkhorstPack()
    for weights in ([-1, 2], [0, 0], [1], [1, np.inf]):
        with pytest.raises(ValueError, match="weight"):
            method.set_k_points(se.KPointList([[0, 0, 0], [0.25, 0, 0]], weights))
    assert list(method.k_points.weights) == [1, 2]
    np.testing.assert_array_equal(method.k_points.points, [[0.25, 0, 0], [-0.25, 0, 0]])


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("units", ["metal", "electron"])
def test_evaluate_uses_full_image_rows_in_frame_units(units):
    frame = atv.units.convert(crystal(), units)
    method = model()
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    cutoff = method.neighbor_cutoff * (2 if units == "electron" else 1)
    driver = atv.Evaluate(units=units).set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    driver.set_evaluator(method).run(frame)
    result = atv.units.convert(frame, "electronic")
    energy, charges, forces = PINS["water-full"]
    assert result.meta["energy"] == pytest.approx(energy, abs=1e-5, rel=0)
    np.testing.assert_allclose(result["atoms"]["charge"], charges, atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        np.column_stack([result["atoms"]["f" + axis] for axis in "xyz"]), forces, atol=1e-4, rtol=0
    )


def test_evaluate_requires_registered_neighbor_list():
    frame = crystal()
    frame.meta["units_style"] = "metal"
    method = model()
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="metal").set_evaluator(method).run(frame)
