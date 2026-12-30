"""Displaced cosine through both public drivers on a periodic angle."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, p p p,
# pair_style zero 3.5, angle 1 2 3 type 1. cosine/shift U=5 or cosine/delta K=2.5.
# run 0 with thermo_modify norm no. Rows give endpoints, theta0 (deg), pe=eangle
# for shift and delta, gather_atoms f and volume * compute pressure NULL angle.
# The two styles have identical forces and virials up to FP64 cancellation.
_PINS = {
    "below": (
        [9.125, 0.25, 1.25],
        [0.125, 1, 9.875],
        107,
        -4.757591082633388,
        0.24240891736661274,
        [
            -0.01916935922842103,
            -0.6325888545378943,
            0.3929718641826313,
            -0.5745482946518418,
            0.7997882655857889,
            0.06017048868921049,
            0.5937176538802628,
            -0.16719941104789465,
            -0.4531423528718418,
        ],
        [
            -0.05264917760305919,
            -0.5252936910788155,
            0.5779428686818746,
            0.7325623877361178,
            -0.38545055309648,
            -0.36994200899848656,
        ],
    ),
    "above": (
        [9.125, 0.25, 1.25],
        [1.5, 0.125, 9.75],
        107,
        -4.465292506125527,
        0.5347074938744734,
        [
            0.3562904849528008,
            1.0020669889297527,
            -0.13360893185730027,
            -0.17891310990086762,
            -1.9932302604320704,
            -0.06634374547396982,
            -0.17737737505193318,
            0.9911632715023178,
            0.1999526773312701,
        ],
        [
            -0.6225485143868175,
            0.8727197212782455,
            -0.2501712068914278,
            0.11162872683192537,
            0.40025089500355043,
            0.008177788070576147,
        ],
    ),
    "minimum": (
        [9.25, 9.75, 0.5],
        [0.25, 1.25, 0.5],
        90,
        -5,
        0,
        [0, 1.5308084989341916e-16, 0, 1.020538999289461e-16, -1.5308084989341916e-16, 0, -1.020538999289461e-16, 0, 0],
        [0, 0, 0, -1.5308084989341916e-16, 0, 0],
    ),
    "planar": (
        [9.25, 9.75, 0.5],
        [0.25, 1.25, 0.5],
        107,
        -4.890761889907589,
        0.10923811009241113,
        [0, -0.7309292618068417, 0, -0.48728617453789447, 0.7309292618068417, 0, 0.48728617453789447, 0, 0],
        [0, 0, 0, 0.7309292618068417, 0, 0],
    ),
    "floor": (
        [9.25, 9.75, 0.5],
        [1.5, 9.7505, 0.5],
        107,
        -3.2333199652224156,
        1.7681144919879737,
        [
            0,
            0.9560122312741343,
            0,
            0.00030592386542593886,
            -1.7208218939238957,
            0,
            -0.0003059238649711915,
            0.7648096626497614,
            0,
        ],
        [-0.00038240483075924203, 0.000382404831325348, 0, -1.5296193256464363e-7, 0, 0],
    ),
    "straight": (
        [9.25, 9.75, 0.5],
        [1.5, 9.75, 0.5],
        107,
        -3.2333200236967494,
        1.769070738193158,
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ),
}


@pytest.mark.parametrize("case", _PINS)
@pytest.mark.parametrize("mode", ["shift", "delta"])
@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_periodic_bend(case, mode, driver):
    left, right, degrees, shift, delta, forces, virial = _PINS[case]
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array([left, [0.25, 9.75, 0.5], right]).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    run = driver(device="cpu", units="lj")
    scale = 5.0 if mode == "shift" else 2.5
    run.set_evaluator(atv.potentials.angle.CosineShift([scale], [np.deg2rad(degrees)], convention=mode))
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)

    energy = shift if mode == "shift" else delta
    eps = np.finfo(float).eps
    for key in ("energy", "energy_angle"):
        if energy == 0:
            # At the minimum the chord length is O(eps).
            assert abs(frame.meta[key]) <= scale * eps**2
        else:
            assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=4 * eps)
    expected = np.r_[forces, virial]
    observed = np.r_[actual.ravel(), frame.meta["stress"]]
    if case == "floor":
        # The first leg lies along x. Its longitudinal force is analytically zero.
        # Subtracting two terms of order K/h gives -4.55e-13 (shift) or 0 (delta).
        assert abs(observed[0]) <= 4 * eps * 2.5 / 0.001
        observed = observed[1:]
        expected = expected[1:]
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=0)


def test_constructor_selects_convention_and_preserves_inputs():
    term = atv.potentials.angle.CosineShift([1, 3], [0.4, 1.8])
    assert term.convention == "shift"
    assert term.scale == [1, 3]
    assert term.theta0 == [0.4, 1.8]
    assert atv.potentials.angle.CosineShift([2], [1], "delta").convention == "delta"
    with pytest.raises(AttributeError):
        term.scale = [0, 1]
    with pytest.raises(ValueError, match="convention"):
        atv.potentials.angle.CosineShift([1], [1], "unknown")
