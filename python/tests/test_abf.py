"""Distance ABF through public Verlet MD. The oracle is the 3D radial shell law."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

import atomiverse as atv


def _pair(bonded=False, units="lj"):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(24.0)
    frame.meta["units_style"] = units
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    for key, offset in zip("xyz", [1, 2, 2], strict=True):
        atoms.insert(key, np.array([6.0 + offset, 6.0]))
        atoms.insert("v" + key, np.zeros(2))
    frame["atoms"] = atoms
    if bonded:
        bonds = molpy.Block()
        for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
            bonds.insert(key, np.array([value], dtype=np.uint32))
        frame["bonds"] = bonds
    return frame


def _check(actual, expected):
    expected = np.asarray(expected)
    error = np.abs(np.asarray(actual) - expected)
    assert np.all(error <= np.where(expected == 0, 1e-10, 1e-8 * np.abs(expected))), (actual, expected)


@pytest.mark.parametrize("k,first", [(0, True), (2, True), (2, False)])
def test_run_radial_shell_law(k, first):
    frame = _pair(bonded=bool(k))
    bias = atv.bias.ABF(atv.bias.DistanceCV(1, 2), 2, 5, 3, 1.5, 4)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    if first:
        md.set_evaluator(bias)
    if k:
        md.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
    if not first:
        md.set_evaluator(bias)
    # Exact shell derivative -2K(r-2)+3/r. The first five radii are 3,
    # then 15/4 in the same bin. Six-sample means are 29/30 and -53/15.
    for n, weight in enumerate([0, 0, 0.5, 1, 1, 1], 1):
        if n == 6:
            for key, offset in zip("xyz", [1.25, 2.5, 2.5], strict=True):
                frame["atoms"].insert(key, np.array([6.0 + offset, 6.0]))
            md.run(frame, 0)
            assert bias.counts() == [0, 5, 0]
            _check(bias.last_bias_force(), 2 * k - 1)
        md.run(frame, 1)
        r = 3 if n < 6 else 3.75
        mean = 1 - 2 * k if n < 6 else (29 / 30 if not k else -53 / 15)
        b = -weight * mean
        radial = -2 * k * (r - 2) + b
        assert bias.counts() == [0, n, 0]
        _check(bias.mean_forces(), [0, mean, 0])
        _check(bias.last_cv(), r)
        _check(bias.last_bias_force(), b)
        _check(frame.meta["energy"], k * (r - 2) ** 2)
        _check(frame.meta["stress"], np.array([1, 4, 4, 2, 2, 4]) * (r * radial / 9))
        for key, factor in zip("xyz", [1, 2, 2], strict=True):
            _check(frame["atoms"]["f" + key], np.array([1, -1]) * (radial * factor / 3))
