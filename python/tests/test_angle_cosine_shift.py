"""Displaced cosine on a periodic angle and its two conventions."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


@pytest.mark.parametrize(
    "mode, scale, energy", [("shift", 5.0, -4.757591082633388), ("delta", 2.5, 0.24240891736661274)]
)
def test_run_periodic_bend(mode, scale, energy):
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, p p p,
    # pair_style zero 3.5, angle 1 2 3 type 1. cosine/shift U=5 or cosine/delta K=2.5,
    # theta0 = 107 deg. run 0 with thermo_modify norm no: pe, fx of the first atom and
    # volume * compute pressure NULL angle xx. Both styles have the same forces.
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    xyz = np.array([[9.125, 0.25, 1.25], [0.25, 9.75, 0.5], [0.125, 1, 9.875]])
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    run = atv.Evaluate(device="cpu", units="lj")
    run.set_evaluator(atv.potentials.angle.CosineShift([scale], [np.deg2rad(107)], convention=mode))
    run.run(frame)
    for key in ("energy", "energy_angle"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    assert frame["atoms"]["fx"][0] == pytest.approx(-0.01916935922842103, rel=1e-8, abs=0)
    assert frame.meta["stress"][0] == pytest.approx(-0.05264917760305919, rel=1e-8, abs=0)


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
