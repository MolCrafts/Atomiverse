"""Fixed-width OPES through public Verlet MD."""

import molpy
import numpy as np
import pytest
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


@pytest.mark.parametrize(
    "cv",
    [
        atv.bias.DistanceCV(1, 2),
        atv.bias.AngleCV(1, 2, 3),
        atv.bias.DihedralCV(1, 2, 3, 4),
        atv.bias.RmsdCV(_pair("metal")),
    ],
)
def test_constructor_exposes_read_only_parameters(cv):
    bias = atv.bias.OPES1D(cv, 0.5, 300, 0.25, bias_factor=5, pace=2)
    snapshot = bias.cv
    assert isinstance(snapshot, type(cv))
    assert snapshot is not cv and snapshot is not bias.cv
    assert (bias.sigma, bias.temperature, bias.barrier, bias.bias_factor, bias.pace) == (0.5, 300, 0.25, 5, 2)
    for name in ("cv", "sigma", "temperature", "barrier", "bias_factor", "pace"):
        with pytest.raises(AttributeError):
            setattr(bias, name, getattr(bias, name))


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


def test_run_resolves_subnormal_density_and_deposited_weight():
    md, bias = _trajectory(barrier=1000)
    frame = _pair()
    axis = np.array([1, 0, 0])
    _place(frame, 2, axis)
    md.run(frame, 3)
    # R=exp(-800) dominates exp(-1250), although both round to zero.
    _place(frame, 22, axis)
    md.run(frame, 1)
    _check(bias.last_bias_energy(), -640)
    _check(bias.last_bias_gradient(), -64)
    _check(frame.meta["stress"], [22 * 64, 0, 0, 0, 0, 0])
    for key, force in zip("xyz", [64, 0, 0], strict=True):
        _check(frame["atoms"]["f" + key], [force, -force])
    # At s=26, log(w2)=-0.8*48²/2. At s=26.5 its log density is
    # -922.1, over 270 log units above the first kernel and regularizer.
    _place(frame, 26, axis)
    md.run(frame, 1)
    _place(frame, 26.5, axis)
    md.run(frame, 0)
    _check(bias.last_bias_energy(), 0.8 * (np.log(2) - 922.1))
    _check(bias.last_bias_gradient(), -1.6)


def test_run_narrow_width_and_repeated_centers():
    md, bias = _trajectory(sigma=1e-200)
    frame = _pair()
    md.run(frame, 7)
    # Identical centers give P/Z=1 irrespective of their weights.
    height = 0.8 * np.log1p(np.exp(-5))
    _check(bias.weights(), [1, np.exp(height), np.exp(height)])
    _check(bias.normalization(), 1e200 / np.sqrt(2 * np.pi))
    _check(bias.last_bias_energy(), height)
    _check(bias.last_bias_gradient(), 0)
    _place(frame, 3)
    md.run(frame, 0)
    _check(bias.last_bias_energy(), -4)
    _check(bias.last_bias_gradient(), 0)


def test_run_symmetric_kernel_slopes_cancel():
    # Choose epsilon so the first bias vanishes at the second center, giving w2=1.
    md, bias = _trajectory(barrier=-0.8 * np.log1p(-np.exp(-0.5)))
    frame = _pair()
    md.run(frame, 3)
    _place(frame, 2.5)
    md.run(frame, 2)
    _place(frame, 2.25)
    md.run(frame, 0)
    _check(bias.weights(), [1, 1])
    _check(bias.last_bias_gradient(), 0)


def test_run_metal_thermal_energy():
    md, bias = _trajectory(units="metal", temperature=300, barrier=0.25)
    frame = _pair("metal")
    md.run(frame, 3)
    # Exact SI definitions of kB and e, R=1 for one kernel at its center.
    amplitude = 0.8 * 300 * 1.380649e-23 / 1.602176634e-19
    _check(bias.last_bias_energy(), amplitude * np.log1p(np.exp(-0.25 / amplitude)))


def test_run_split_continuation_and_frame_reset():
    def trajectory(chunks):
        md, bias = _trajectory(dt=0.01)
        frame = _pair()
        frame["atoms"].insert("vx", np.array([0.5, -0.5]))
        for steps in chunks:
            md.run(frame, steps)
        return frame, bias, md

    full, reference, _ = trajectory([7])
    split, bias, md = trajectory([2, 1, 0, 2, 2])
    assert reference.n_kernels() == bias.n_kernels() == 3
    assert bias.centers()[0] != bias.centers()[-1]
    _check(bias.centers(), reference.centers())
    _check(bias.weights(), reference.weights())
    _check(bias.normalization(), reference.normalization())
    for prefix in ("", "v", "f"):
        for axis in "xyz":
            _check(split["atoms"][prefix + axis], full["atoms"][prefix + axis])
    for key in ("energy", "stress"):
        _check(split.meta[key], full.meta[key])
    saved = bias.centers()
    md.run(_pair(), 0)
    assert len(saved) == 3 and bias.centers() == []
    _check(bias.normalization(), 0)


@pytest.mark.parametrize("first", [True, False])
def test_run_rejects_abf(first):
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    cv = atv.bias.DistanceCV(1, 2)
    abf = atv.bias.ABF(cv, 0, 5, 1, 1, 1)
    bias = atv.bias.OPES1D(cv, 0.5, 1, 4)
    md.set_evaluator(abf if first else bias)
    md.set_evaluator(bias if first else abf)
    with pytest.raises(ValueError, match="ABF"):
        md.run(_pair(), 1)


def test_run_requires_top_level_md():
    bias = atv.bias.OPES1D(atv.bias.DistanceCV(1, 2), 0.5, 1, 4)
    assert bias.device == "cpu"
    with pytest.raises(AttributeError):
        bias.device = "cuda"
    with pytest.raises(ValueError, match="top-level"):
        atv.Evaluate(units="lj").set_evaluator(bias).run(_pair())


def test_run_aligned_rmsd_force_and_virial():
    # Two atoms separated by 2 then 2.5 angstroms have fitted RMSD 1/4.
    axis = np.array([1, 0, 0])
    frame = _pair("metal")
    _place(frame, 2, axis)
    bias = atv.bias.OPES1D(atv.bias.RmsdCV(frame), 0.5, 300, 0.25, 5, 1)
    md = atv.md.MD(units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    md.run(frame, 2)
    _place(frame, 2.5, axis)
    md.run(frame, 0)
    amplitude = 0.8 * 300 * 1.380649e-23 / 1.602176634e-19
    force = 0.5 * amplitude / (1 + np.exp(0.125 - 0.25 / amplitude))
    _check(bias.last_cv(), 0.25)
    _check(frame["atoms"]["fx"], [force, -force])
    _check(frame.meta["stress"], [2.5 * force, 0, 0, 0, 0, 0])
