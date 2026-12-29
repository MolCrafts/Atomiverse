"""Fixed-width OPES through public Verlet MD."""

import molpy
import numpy as np
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

import atomiverse as atv

_DIRECTION = np.array([2, -3, 6]) / 7


def _place(frame, radius, direction=_DIRECTION):
    for axis, offset in zip("xyz", radius * direction, strict=True):
        frame["atoms"].insert(axis, np.array([32 + offset, 32.0]))


def _pair(units="lj"):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(80.0)
    frame.meta["units_style"] = units
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    for axis in "xyz":
        atoms.insert("v" + axis, np.zeros(2))
    frame["atoms"] = atoms
    _place(frame, 2)
    return frame


def _check(actual, expected):
    expected = np.asarray(expected)
    error = np.abs(np.asarray(actual) - expected)
    assert np.all(error <= np.where(expected == 0, 1e-10, 1e-8 * np.abs(expected))), (actual, expected)


def _trajectory(dt=0.0, units="lj", sigma=0.5, temperature=1, barrier=4):
    md = atv.md.MD(units=units)
    md.set_integrator(atv.md.integrator.VelocityVerlet(dt))
    bias = atv.bias.OPES1D(atv.bias.DistanceCV(1, 2), sigma, temperature, barrier, bias_factor=5, pace=2)
    md.set_evaluator(bias)
    return md, bias


def test_run_weighted_density_and_cartesian_outputs():
    # Invernizzi & Parrinello (2020), doi:10.1021/acs.jpclett.0c00497, Eqs. 5,7,8 and SI 9,10.
    # Decimal (80 digits), full Z = mean(P(center)), no compression. Reduced kBT=1,
    # sigma=1/2, gamma=5, B=4. Columns: steps, s, kernel count, V and dV/ds.
    centers = [2, 2.5, 1.75, 2]
    weights = [1, 0.6762707237961276, 0.85752539270826, 1.1180641239965647]
    totals = [0, 1, 1.6762707237961276, 2.5337961165043876, 3.651860240500952]
    norms = [0, 0.7978845608028654, 0.640913004920576, 0.5970148103461138, 0.6421127669044598]
    frame = _pair()
    md, bias = _trajectory()
    for steps, radius, n, energy, slope in [
        (1, 2, 0, 0, 0),
        (1, 2, 0, 0, 0),
        (1, 2, 1, 0.005372278791294455, 0),
        (1, 2.25, 1, -0.0939151244765328, -0.7939382069857114),
        (1, 2.5, 2, -0.0331259789972625, -0.7511948405759765),
        (1, 2.125, 2, 0.0803654700109351, 0.15104820894097343),
        (1, 1.75, 3, 0.03162319383023072, 0.6251044542021456),
        (1, 2.375, 3, -0.03458840821763674, -0.7869381517447255),
        (1, 2, 4, 0.09387351678097829, 0.015394380409552409),
        (0, 2.125, 4, 0.07567283862200626, -0.3050147458859521),
        (0, 1.5, 4, -0.24902884480893575, 1.3720799950224392),
        (0, 3.25, 4, -1.7209192125745012, -2.7633233787194484),
        (0, 26, 4, -4, 0),
    ]:
        _place(frame, radius)
        md.run(frame, steps)
        assert bias.n_kernels() == n
        _check(bias.centers(), centers[:n])
        _check(bias.weights(), weights[:n])
        _check(bias.weight_sum(), totals[n])
        _check(bias.normalization(), norms[n])
        _check(bias.last_cv(), radius)
        _check(bias.last_bias_energy(), energy)
        _check(bias.last_bias_gradient(), slope)
        _check(frame.meta["energy"], energy)
        force = -slope * _DIRECTION
        for axis, component in zip("xyz", force, strict=True):
            _check(frame["atoms"]["f" + axis], [component, -component])
        virial = radius * np.outer(_DIRECTION, force)
        _check(frame.meta["stress"], virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
