"""Soft-core class-II energies, forces and extensive virials in reduced units."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_CLASS2")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

BULK = [[0.25, 2, 3], [11.25, 2.375, 3.625], [1.625, 2.75, 2.5], [11.75, 3.875, 2.75]]
NEAR = [[4, 4, 4], [4 + 2**-10, 4 - 2**-9, 4 + 3 * 2**-10]]
OVERLAP = [[4, 4, 4], [4, 4, 4]]
# LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0), units lj, atom_style atomic,
# p p p, mass * 1. Pair style lj/class2/soft 2 0.5 3, or lj/class2 3 for
# "ordinary". Pair coefficients below with type IDs increased by one.
# pair_modify mix sixthpower tail no, shift yes only for "shift".
# neighbor 0.3 bin, thermo_modify norm no, run 0. Each row holds
# pe = epair = evdwl, then gather_atoms('f',1,3) and vol times
# compute pressure NULL pair in xx, yy, zz, xy, xz, yz order.
MIXED = [
    -0.1538251031539199,
    0.12140159775844903,
    0.10357020268932982,
    0.21051236825897912,
    -0.04726348078978446,
    -0.14136315960017748,
    -0.06065300164395955,
    -0.023170344746416608,
    0.020500595042326937,
    0.003965736538900321,
    -0.05096777222224795,
    0.01729236186852072,
    -0.2958931137888737,
    -0.1306661367726965,
    -0.10292536273840458,
    0.04088814287458561,
    0.16090529684911667,
    -0.0052125600648449955,
]
PINS = {
    "mixed": (-0.11402443371367721, MIXED),
    "shift": (-0.10961969690400486, MIXED),
    "override": (
        -0.37081752706608645,
        [
            -0.5414740494658572,
            0.33075024815055015,
            0.32452402895924903,
            0.5768736560585949,
            -0.18589089297052888,
            -0.3706916110537698,
            -0.0882273797582269,
            -0.0048594184917036334,
            0.02338397952952185,
            0.05282777316548924,
            -0.13999993668831764,
            0.022783602564998923,
            -0.7246001898089014,
            -0.3358535300233218,
            -0.24907014731461685,
            0.2492091608885952,
            0.39145278162436287,
            -0.0787521146886494,
        ],
    ),
    "near": (
        1.0714403840893394,
        [
            -1.3713441197909073e-11,
            2.7426882395818146e-11,
            -4.114032359372722e-11,
            1.3713441197909073e-11,
            -2.7426882395818146e-11,
            4.114032359372722e-11,
            1.3392032419833686e-14,
            5.3568129679334746e-14,
            1.2052829177849025e-13,
            -2.6784064839667373e-14,
            4.0176097259488134e-14,
            -8.035219451900212e-14,
        ],
    ),
    "overlap": (1.0714403840893705, [0.0] * 12),
    "off": (0, [0.0] * 18),
    "full": (
        -0.83414476003012,
        [
            -1.2015454221713049,
            0.9125627777903159,
            0.8057932209755057,
            1.6136511604701897,
            -0.378126582133647,
            -1.0787384099542718,
            -0.4402466826453736,
            -0.16941132593067973,
            0.14898894136802382,
            0.028140944346488533,
            -0.3650248697259891,
            0.12395624761074225,
            -2.233060821280823,
            -0.9532775934843567,
            -0.7796950388081174,
            0.3276984438419569,
            1.2216200805299335,
            -0.060367233436692924,
        ],
    ),
    "ordinary": (
        -0.8341447600301198,
        [
            -1.2015454221713044,
            0.9125627777903158,
            0.8057932209755053,
            1.6136511604701893,
            -0.3781265821336469,
            -1.0787384099542714,
            -0.4402466826453736,
            -0.16941132593067973,
            0.14898894136802382,
            0.02814094434648852,
            -0.36502486972598913,
            0.12395624761074227,
            -2.233060821280822,
            -0.953277593484357,
            -0.7796950388081174,
            0.3276984438419569,
            1.221620080529933,
            -0.06036723343669248,
        ],
    ),
}


def frame_for(xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.arange(len(xyz), dtype=np.uint64) % 2)
    frame["atoms"] = atoms
    return frame


@needs_neighbor
@pytest.mark.parametrize("case", PINS)
def test_evaluate_matches_reference(case):
    frame = frame_for({"near": NEAR, "overlap": OVERLAP}.get(case, BULK))
    coupling = {"off": 0, "full": 1, "ordinary": 1}.get(case, 0.375)
    coeffs = {(0, 0): [0.8, 1.05, coupling, 2.75], (1, 1): [1.3, 0.95, coupling, 3.0]}
    if case == "override":
        coeffs[0, 1] = [0.9, 1.125, 0.625, 2.25]
    term = atv.potentials.pair.LJClass2Soft(coeffs, cutoff=3.0, shift=case == "shift")
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    driver.set_evaluator(term).run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    actual = np.array([frame.meta["energy"], frame.meta["energy_pair"], *forces.ravel(), *frame.meta["stress"]])
    energy, values = PINS[case]
    expected = np.array([energy, energy, *values])
    np.testing.assert_array_equal(actual[expected == 0], 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0, equal_nan=False)


@pytest.mark.parametrize("radius", [None, pytest.param(2.9, marks=needs_neighbor)])
def test_evaluate_requires_covering_neighbor_list(radius):
    driver = atv.Evaluate(device="cpu", units="lj")
    if radius is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(radius, 0.3))
    driver.set_evaluator(atv.potentials.pair.LJClass2Soft(1, 1, 3, lambda_=0.375))
    with pytest.raises(RuntimeError, match="neighbor"):
        driver.run(frame_for(BULK))


def test_scalar_parameters_at_zero_coupling():
    term = atv.potentials.pair.LJClass2Soft(1.25, 0.97, 3, alpha=0.6, n=1.5, lambda_=0, shift=True, special=[0, 0.5, 1])
    assert (term.epsilon, term.sigma, term.lambda_) == (1.25, 0.97, 0)
    assert term.coeffs == {(0, 0): [1.25, 0.97, 0]}
    assert (term.alpha, term.n, term.shift, term.special) == (0.6, 1.5, True, [0, 0.5, 1])
    assert term.cutoff == term.default_cutoff == 3
    for name in ("epsilon", "sigma", "lambda_", "alpha", "n", "shift", "special", "coeffs", "default_cutoff", "cutoff"):
        with pytest.raises(AttributeError):
            setattr(term, name, getattr(term, name))


def test_typed_parameters_and_resolved_cutoff():
    rows = {(0, 0): [1, 1, 0.5, 2.75], (1, 1): [2, 1.1, 0, 2.5], (1, 0): [3, 1.2, 0.25, 2]}
    term = atv.potentials.pair.LJClass2Soft(coeffs=rows, cutoff=4.0)
    assert term.cutoff == 2.75
    assert term.default_cutoff == 4
    assert term.epsilon is term.sigma is term.lambda_ is None
    assert (term.alpha, term.n, term.shift, term.special) == (0.5, 2, False, [1, 1, 1])
    rows[0, 1] = rows.pop((1, 0))
    assert term.coeffs == rows
    term.coeffs[1, 1][0] = 0
    assert term.coeffs[1, 1][0] == 2


@needs("ATV_BUILD_MD")
def test_md_registration():
    term = atv.potentials.pair.LJClass2Soft(coeffs={(0, 0): [1, 1, 0.5, 2.75]}, cutoff=4.0)
    atv.md.MD(device="cpu", units="lj").set_evaluator(term)
