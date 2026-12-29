"""Scaled Uhlenbeck–Ford energy, forces and extensive pair virial."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv

BULK = [[0.25, 2, 3], [11.25, 2.375, 3.625], [1.625, 2.75, 2.5], [11.75, 3.875, 2.75]]
CORE = [[4, 4, 4], [4 + 2**-10, 4 - 2**-9, 4 + 3 * 2**-10]]
WEAK = [[4, 4, 4], [5.75, 3.25, 4.5]]
EDGE = [[4, 4, 4], [7, 4, 4]]
# LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0), units lj, atom_style atomic,
# periodic 12 x 13 x 14, mass * 1. create_atoms single in the order above,
# type IDs increased by one. pair_style ufm 3, pair_coeff as below,
# pair_modify mix geometric tail no shift yes only for "shift", neighbor 0.3 bin,
# thermo_modify norm no, run 0 pre yes post no. Each pin holds pe = epair = evdwl,
# gather_atoms('f',1,3), then vol times compute pressure NULL pair (xx yy zz xy xz yz).
MIXED = [
    0.5480043965804584,
    -0.3643281712534456,
    -0.3315994651079715,
    -0.7185569618131873,
    -0.1300802218532522,
    0.5802999795124459,
    0.11810057684460538,
    0.018446946603379887,
    -0.034832887649262415,
    0.052451988388123635,
    0.47596144650331784,
    -0.21386762675521195,
    0.8547192607804581,
    0.8574828389512863,
    0.43357083770871296,
    -0.08253594981875997,
    -0.5212613866525757,
    -0.20951397358580193,
]
PINS = {
    "mixed": (0.5064841182978663, MIXED),
    "shift": (0.50062663104863, MIXED),
    "cross": (
        0.5742115281112706,
        [
            0.5667267878141578,
            -0.4031517361439635,
            -0.3327000702364068,
            -0.7218437802259134,
            -0.1256436033548634,
            0.5832640362877228,
            0.13333748493314998,
            0.004747914150442976,
            -0.034818095314857314,
            0.02177950747860563,
            0.524047425348384,
            -0.21574587073645876,
            0.8942930682696919,
            0.9390335068829785,
            0.43588553802137,
            -0.12985172736246978,
            -0.5232659819774224,
            -0.21191306550910705,
        ],
    ),
    "core": (
        14.004213188001195,
        [
            -175.5421071435216,
            351.0842142870432,
            -526.6263214305648,
            175.5421071435216,
            -351.0842142870432,
            526.6263214305648,
            0.17142783900737868,
            0.6857113560292873,
            1.5428505510662944,
            -0.34285567801475736,
            0.5142835170222497,
            -1.0285670340440447,
        ],
    ),
    "weak": (
        1.2987740744261163e-7,
        [
            -0.000001818283872726478,
            7.792645168827763e-7,
            -5.195096779218509e-7,
            0.000001818283872726478,
            -7.792645168827763e-7,
            5.195096779218509e-7,
            0.0000031819967772713375,
            5.844483876620822e-7,
            2.597548389609253e-7,
            -0.0000013637129045448582,
            9.09141936363239e-7,
            -3.896322584413882e-7,
        ],
    ),
    "cut": (0, [0.0] * 12),
    "off": (0, [0.0] * 12),
}


def frame_for(xyz, types):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    if types is not None:
        atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize("case", PINS)
def test_evaluate_matches_reference(case):
    xyz = {"core": CORE, "weak": WEAK, "cut": EDGE, "off": WEAK}.get(case, BULK)
    if xyz is BULK:
        frame = frame_for(xyz, [0, 1, 0, 1])
        rows = {(0, 0): [0.8, 0.85, 2.75], (1, 1): [1.3, 1.25, 3.0]}
        if case == "cross":
            rows[1, 0] = [0.9, 1.125, 2.25]
        term = atv.potentials.pair.UhlenbeckFord(rows, cutoff=3.0, shift=case == "shift")
    else:
        frame = frame_for(xyz, [0, 0])
        params = {"core": (1.2, 1.25), "weak": (0.7, 0.5), "cut": (1.2, 1), "off": (0, 1)}
        term = atv.potentials.pair.UhlenbeckFord(*params[case], cutoff=3.0)
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.3))
    driver.set_evaluator(term).run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    actual = np.array([frame.meta["energy"], frame.meta["energy_pair"], *forces.ravel(), *frame.meta["stress"]])
    energy, values = PINS[case]
    expected = np.array([energy, energy, *values])
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[expected == 0], 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0, equal_nan=False)


@pytest.mark.parametrize("radius", [None, 2.9])
def test_evaluate_requires_covering_neighbor_list(radius):
    driver = atv.Evaluate(device="cpu", units="lj")
    if radius is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(radius, 0.3))
    driver.set_evaluator(atv.potentials.pair.UhlenbeckFord(1, 1, 3))
    with pytest.raises(RuntimeError, match=r"(?i)neighbor"):
        driver.run(frame_for(WEAK, [0, 0]))


@pytest.mark.parametrize("types, error", [(None, RuntimeError), ([0, 1], ValueError)])
def test_evaluate_requires_covered_types(types, error):
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    driver.set_evaluator(atv.potentials.pair.UhlenbeckFord({(0, 0): [1, 1]}, 3))
    with pytest.raises(error, match="type_id"):
        driver.run(frame_for(WEAK, types))


def test_scalar_parameters_are_read_only():
    term = atv.potentials.pair.UhlenbeckFord(1.25, 0.97, 3, shift=True, special=[0, 0.5, 1])
    assert (term.epsilon, term.sigma, term.shift, term.special) == (1.25, 0.97, True, [0, 0.5, 1])
    assert term.coeffs == {(0, 0): [1.25, 0.97]}
    assert term.cutoff == term.default_cutoff == 3
    for name in ("epsilon", "sigma", "shift", "special", "coeffs", "default_cutoff", "cutoff"):
        with pytest.raises(AttributeError):
            setattr(term, name, getattr(term, name))


def test_typed_parameters_report_largest_resolved_cutoff():
    rows = {(0, 0): [1, 1, 2.75], (1, 1): [2, 1.1, 2.5], (1, 0): [3, 1.2, 3.5]}
    term = atv.potentials.pair.UhlenbeckFord(coeffs=rows, cutoff=4.0)
    assert term.cutoff == 3.5
    assert term.default_cutoff == 4
    assert term.epsilon is term.sigma is None
    rows[0, 1] = rows.pop((1, 0))
    assert term.coeffs == rows
    term.coeffs[1, 1][0] = 0
    assert term.coeffs[1, 1][0] == 2


def test_md_registration():
    term = atv.potentials.pair.UhlenbeckFord(1, 1, 3)
    md = atv.md.MD(device="cpu", units="lj")
    md.set_neighbor(atv.neighbor.NeighborList(term.cutoff, 0.3))
    md.set_evaluator(term)
