"""Unwrapped point-charge moments across periodic boundaries."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.md import MD, ClassicalPolarization
from atomiverse.md.integrator import VelocityVerlet


@pytest.fixture
def frame():
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    for axis, a, b, sign in zip("xyz", (7.5, 0.5, 11.5), (3, 4, 5), (1, -1, 1)):
        atoms.insert(axis, np.array([a, b]))
        atoms.insert("v" + axis, np.array([sign, 0.0]))
        atoms.insert("i" + axis, np.array([0, -sign], dtype=np.int32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.ortho([8.0, 10.0, 12.0])
    frame["atoms"] = atoms
    return frame


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def sim(request):
    sim = MD(units="metal", device=request.param)
    sim.set_integrator(VelocityVerlet(1.0))
    sim.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.0))
    return sim


@pytest.mark.parametrize("split", [False, True])
def test_run_tracks_unwrapped_charge_moment(frame, sim, split):
    assert atv.md.ClassicalPolarization is ClassicalPolarization
    frame["atoms"].insert("charge", np.array([1.0, -1.0]))
    pol = ClassicalPolarization(device=sim.device)
    sim.set_observer(pol)
    if split:
        sim.run(frame, 1)
        first = pol.dipole, pol.polarization
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        for axis, pos, sign in zip("xyz", (0.5, 9.5, 0.5), (1, -1, 1)):
            assert atoms[axis][order[0]] == pytest.approx(pos, abs=1e-14, rel=0)
            np.testing.assert_array_equal(atoms["i" + axis][order], [sign, -sign])

    sim.run(frame, 1 if split else 2)
    assert pol.dipole == pytest.approx([14.5, -15.5, 20.5], abs=1e-14, rel=0)
    assert pol.polarization == pytest.approx(
        [29 / 1920, -31 / 1920, 41 / 1920], abs=1e-14, rel=0
    )
    assert [pol.px, pol.py, pol.pz] == list(pol.polarization)
    if split:
        assert first[0] == pytest.approx([13.5, -14.5, 19.5], abs=1e-14, rel=0)
        assert first[1] == pytest.approx(
            [9 / 640, -29 / 1920, 13 / 640], abs=1e-14, rel=0
        )


def test_run_requires_explicit_charges(frame, sim):
    pol = ClassicalPolarization(device=sim.device)
    sim.set_observer(pol)
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(frame, 1)
    frame["atoms"].insert("charge", np.zeros(2))
    sim.run(frame, 1)
    assert list(pol.dipole) == list(pol.polarization) == [0.0] * 3


def test_run_retains_observer(frame, sim):
    frame["atoms"].insert("charge", np.array([1.0, -1.0]))
    sim.set_observer(ClassicalPolarization(device=sim.device))
    gc.collect()
    sim.run(frame, 1)
    np.testing.assert_array_equal(np.sort(frame["atoms"]["ix"]), [-1, 1])


def test_run_unwraps_tilted_cell(frame, sim):
    frame.box = molpy.Box.from_lengths_tilts([8, 10, 12], [2, -1, 2])
    atoms = frame["atoms"]
    atoms.insert("charge", np.array([1.0, -1.0]))
    for axis, a, b, v in zip(
        "xyz", (107 / 16, 2.5, 11.25), (4.5, 6, 6), (5 / 8, -1, 1.5)
    ):
        atoms.insert(axis, np.array([a, b]))
        atoms.insert("v" + axis, np.array([v, 0.0]))
    pol = ClassicalPolarization(device=sim.device)
    sim.set_observer(pol)
    sim.run(frame, 1)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    for axis, sign in zip("xyz", (1, -1, 1)):
        np.testing.assert_array_equal(atoms["i" + axis][order], [sign, -sign])
    assert pol.dipole == pytest.approx([125 / 16, -12.5, 18.75], abs=1e-14, rel=0)
    assert pol.polarization == pytest.approx(
        [25 / 3072, -5 / 384, 5 / 256], abs=1e-14, rel=0
    )


def test_set_observer_checks_device(sim):
    assert isinstance(ClassicalPolarization(), _cpp.ClassicalPolarization)
    other = "cuda" if sim.device == "cpu" else "cpu"
    if hasattr(_cpp, "_CudaMD"):
        with pytest.raises(ValueError, match="ClassicalPolarization.*constructed"):
            sim.set_observer(ClassicalPolarization(device=other))
    else:
        with pytest.raises(ValueError, match="unavailable"):
            ClassicalPolarization(device=other)
