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


def test_constructor_exposes_read_only_parameters():
    cv = atv.bias.DistanceCV(1, 2)
    bias = atv.bias.ABF(cv, 0.5, 5.5, 10, 1.5, 4)
    snapshot = bias.cv
    assert isinstance(snapshot, atv.bias.DistanceCV)
    assert snapshot is not cv and snapshot is not bias.cv
    assert (bias.lower, bias.upper, bias.bins, bias.temperature, bias.full_samples) == (0.5, 5.5, 10, 1.5, 4)
    for name in ("cv", "lower", "upper", "bins", "temperature", "full_samples"):
        with pytest.raises(AttributeError):
            setattr(bias, name, getattr(bias, name))


def test_run_returns_bias_state_and_resets_on_new_frame():
    frame = _pair(bonded=True)
    bias = atv.bias.ABF(atv.bias.DistanceCV(1, 2), 2, 5, 3, 1.5, 4)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    md.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
    md.run(frame, 1)
    md.run(frame, 2)
    # Exact shell derivative -2K(r-2)+3/r = -3 at K = 2, r = 3, half of it
    # applied at the third of four full samples.
    assert bias.counts() == [0, 3, 0]
    _check(bias.mean_forces(), [0, -3, 0])
    _check(bias.last_cv(), 3)
    _check(bias.last_bias_force(), 1.5)
    _check(frame.meta["energy"], 2)
    for key, factor in zip("xyz", [1, 2, 2], strict=True):
        _check(frame["atoms"]["f" + key], np.array([1, -1]) * (-2.5 * factor / 3))
    md.run(_pair(bonded=True), 1)
    assert bias.counts() == [0, 1, 0]


def test_run_metal_thermal_energy():
    md = atv.md.MD(units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    bias = atv.bias.ABF(atv.bias.DistanceCV(1, 2), 0, 5, 1, 300, 1)
    md.set_evaluator(bias)
    md.run(_pair(units="metal"), 1)
    # Exact SI definitions of kB and e. 2 kBT / (3 angstroms), in eV/angstrom.
    _check(bias.last_bias_force(), -200 * 1.380649e-23 / 1.602176634e-19)


@pytest.mark.parametrize("duplicate", [True, False])
def test_run_rejects_multiple_adaptive_biases(duplicate):
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    cv = atv.bias.DistanceCV(1, 2)
    bias = atv.bias.ABF(cv, 0, 5, 1, 1.5, 1)
    md.set_evaluator(bias)
    md.set_evaluator(bias if duplicate else atv.bias.Metadynamics1D(cv, 1, 1, 1))
    with pytest.raises(ValueError, match="ABF"):
        md.run(_pair(), 1)
