"""Molecular D3(BJ) through Evaluate. The C++ D3BJ tests cover the geometries.

One water with simple-dftd3 1.7.0, s-dftd3 INPUT.xyz --bj FUNCTIONAL --grad
gradient.txt --json result.json --noedisp. Bohr, Ha and Ha/Bohr.
PBE (s6, s8, a1, a2) = (1, 0.7875, 0.4289, 4.4407) are the defaults, ωB97M below.
Both use s9 = 0 and coordination/pair cutoffs of 40/60 Bohr.
"""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _HARTREE_IN_EV, _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM

skip_module_unless("ATV_BUILD_HF")

_WATER = [
    [0.0, 0.0, 0.0],
    [1.8708288633194112, 0.0944863062282531, -0.07558904498260248],
    [-0.6047123598608198, 1.7007535121085557, 0.2645616574391087],
]


def _frame(numbers, xyz, units="electron"):
    positions = np.asarray(xyz, dtype=float)
    if units == "metal":
        positions = positions / _ANGSTROM_IN_BOHR
    atoms = dict(zip("xyz", positions.T, strict=True))
    if numbers is not None:
        atoms["atomic_number"] = np.asarray(numbers, dtype=np.uint32)
    return molpy.Frame({"atoms": atoms}, meta={"units_style": units}, box=molpy.Box.cube(200))


def _forces(frame):
    return np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])


@pytest.mark.parametrize(
    "params, energy, gradient",
    [
        (
            (),
            -0.000359373321943368,
            [
                [2.059668302480735e-06, 1.4526618011668008e-06, 1.0383585179725684e-07],
                [-5.877696876339325e-07, -1.3885106977993862e-06, -1.6471945889184528e-07],
                [-1.4718986148468029e-06, -6.415110336741444e-08, 6.08836070945885e-08],
            ],
        ),
        (
            (1.0, 0.3908, 0.5660, 3.1280),
            -0.0007539674135172252,
            [
                [3.7976982769343622e-06, 2.3918223357143405e-06, 1.516981520669091e-07],
                [7.063016147560387e-06, -7.776240703889957e-06, -1.4134076900710623e-06],
                [-1.0860714424494748e-05, 5.384418368175616e-06, 1.2617095380041528e-06],
            ],
        ),
    ],
    ids=["pbe", "wb97m"],
)
def test_run_retains_temporary_and_converts_metal_units(params, energy, gradient):
    frame = _frame([8, 1, 1], _WATER, "metal")
    driver = atv.Evaluate(units="metal").set_evaluator(atv.scf.D3BJ(*params))
    gc.collect()
    driver.run(frame)
    assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-10, rel=0)
    forces = _forces(frame) / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
    np.testing.assert_allclose(forces, -np.array(gradient), atol=1e-9, rtol=0)


def test_run_includes_coordination_only_neighbor():
    frame = _frame([6, 6, 6], [[0, 0, 0], [3, 0, 0], [-4, 0, 0]])
    # Only the first two disperse. The third can change their C6 through coordination.
    for cutoff in (5.0, 3.5):
        term = atv.scf.D3BJ(cn_cutoff=cutoff, pair_cutoff=3.5)
        atv.Evaluate(units="electron").set_evaluator(term).run(frame)
        force = _forces(frame)[2, 0]
        if cutoff == 5.0:
            assert abs(force) > 1e-9
        else:
            assert force == 0


def test_constructor_has_read_only_device():
    term = atv.scf.D3BJ()
    assert term.device == "cpu"
    with pytest.raises(AttributeError):
        term.device = "cuda"


@pytest.mark.parametrize("key", ["s6", "s8", "a1", "a2", "cn_cutoff", "pair_cutoff"])
@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_constructor_rejects_negative_or_nonfinite_argument(key, value):
    with pytest.raises(ValueError, match="D3BJ"):
        atv.scf.D3BJ(**{key: value})


@pytest.mark.parametrize("params", [{"cn_cutoff": 0}, {"pair_cutoff": 0}, {"a1": 0, "a2": 0}])
def test_constructor_rejects_zero_cutoff_or_damping_radius(params):
    with pytest.raises(ValueError, match="D3BJ"):
        atv.scf.D3BJ(**params)


@pytest.mark.parametrize("params", [{"a1": 0}, {"a2": 0}])
def test_constructor_accepts_zero_scales_and_one_zero_damping_coefficient(params):
    atv.scf.D3BJ(s6=0, s8=0, **params)


@pytest.mark.parametrize("numbers", [None, [104]])
def test_run_requires_elemental_identity(numbers):
    frame = _frame(numbers, [[0, 0, 0]])
    with pytest.raises((ValueError, RuntimeError), match=r"atomic_number|elemental Z"):
        atv.Evaluate(units="electron").set_evaluator(atv.scf.D3BJ()).run(frame)
