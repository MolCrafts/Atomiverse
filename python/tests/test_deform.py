"""Public MD.set_deform configuration and stationary affine remap."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import tolerance

skip_module_unless("ATV_BUILD_MD")

from atomiverse._binding import _cpp
from atomiverse.md import MD
from atomiverse.md.barostat import BerendsenBarostat
from atomiverse.md.integrator import NoseHooverNH, NvtSllod
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def device(request):
    return request.param


@pytest.mark.parametrize("mode", ["erate", "trate"])
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("rate", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("tilts", [[0, 0, 0], [1.4, 0.8, 1.6]])
def test_set_deform_preserves_fractional_positions(device, mode, axis, rate, tilts):
    cell = np.array([[12, tilts[0], tilts[1]], [0, 14, tilts[2]], [0, 0, 16.0]])
    fractional = np.array([[0.25, 0.5], [0.2, 0.6], [0.3, 0.7]])
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts([12, 14, 16], tilts)
    atoms = molpy.Block()
    for key, coords in zip("xyz", cell @ fractional, strict=True):
        atoms.insert(key, coords)
        atoms.insert("v" + key, np.zeros(2))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    frame["atoms"] = atoms

    for chunks in [(4,), (1, 3)]:
        sample = frame.copy()
        sim = MD(device=device, dt=0.01, units="lj")
        sim.set_neighbor(NeighborList(2.5)).set_evaluator(LJCut(1, 1, 2.5))
        # The integrator publishes 0.01, overriding the supplied 0.03.
        assert sim.set_deform(mode, rate, 0.03, axis) is sim
        elapsed = 0
        for steps in chunks:
            sim.run(sample, steps)
            elapsed += steps
            strain = rate * elapsed * 0.01
            expected = cell.copy()
            expected[axis] *= 1 + strain if mode == "erate" else np.exp(strain)
            actual = np.asarray(sample.box.matrix)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
            order = np.argsort(sample["atoms"]["tag"])
            xyz = np.stack([sample["atoms"][k] for k in "xyz"])[:, order]
            # A step rounds the remapped position once, a fraction of the cell.
            atol = tolerance(device, 0.0, elapsed + 1, "integration")
            np.testing.assert_allclose(np.linalg.solve(actual, xyz), fractional, rtol=1e-12, atol=atol)


@pytest.mark.parametrize(
    "args",
    [
        ("unknown", 1, 1),
        ("erate", np.inf, 1),
        ("trate", np.nan, 1),
        ("erate", 1, 0),
        ("trate", 1, -1),
        ("trate", 1, np.nan),
        ("erate", 1, 1, -1),
        ("erate", 1, 1, 3),
    ],
)
def test_set_deform_invalid_arguments_leave_slot_free(device, args):
    sim = MD(device=device)
    with pytest.raises(ValueError, match="set_deform"):
        sim.set_deform(*args)
    sim.set_deform("erate", 0, 1)


@pytest.mark.parametrize(
    "setter, component",
    [
        ("set_barostat", BerendsenBarostat(0, 1, 0.01, 100)),
        ("set_integrator", NoseHooverNH(1, 1, 0, 1, 0.01)),
        ("set_integrator", NvtSllod(1, 1, 0.01, 0.01, 0)),
    ],
)
def test_set_deform_conflicts_in_either_order(device, setter, component):
    first = MD(device=device).set_deform("erate", 1, 0.01)
    with pytest.raises(ValueError, match="box"):
        getattr(first, setter)(component)
    second = MD(device=device)
    getattr(second, setter)(component)
    with pytest.raises(ValueError, match="box"):
        second.set_deform("erate", 1, 0.01)


def test_set_deform_rejects_duplicate(device):
    sim = MD(device=device).set_deform("erate", 1, 0.01)
    with pytest.raises(ValueError, match="box"):
        sim.set_deform("trate", 1, 0.01)


def test_set_deform_after_run(device, argon_frame):
    sim = MD(device=device, dt=0.01, units="lj")
    sim.set_neighbor(NeighborList(2.5)).set_evaluator(LJCut(1, 1, 2.5))
    sim.run(argon_frame, 1)
    with pytest.raises(RuntimeError, match="already run"):
        sim.set_deform("erate", 0, 0.01)


@pytest.mark.parametrize("vx", [0.0, -0.5])
def test_set_deform_returns_requested_virial_after_compression(device, tmp_path, vx):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    for key, separation in zip("xyz", (2.6, 0, 0), strict=True):
        atoms.insert(key, np.array([1.0, 1.0 + separation]))
        atoms.insert("v" + key, np.array([0.0, vx if key == "x" else 0.0]))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms

    sim = MD(device=device, dt=0.1, units="lj")
    sim.set_neighbor(NeighborList(2.5)).set_evaluator(LJCut(1, 1, 2.5))
    sim.set_deform("erate", -1, 0.03)
    if device == "cuda":
        sim.set_pressure_series(tmp_path / "pressure.csv", 1, 1.0, 0)
    sim.run(frame, 1)

    # Initially outside the cutoff, the pair contributes only after remap.
    # Drift must precede deformation so the displacement scales too.
    distance = (2.6 + vx * 0.1) * 0.9
    largest = np.max(frame["atoms"]["x"])
    atol = tolerance(device, 0.0, 2 * largest, "integration")
    np.testing.assert_allclose(np.ptp(frame["atoms"]["x"]), distance, rtol=1e-12, atol=atol)
    inv6 = distance**-6
    xx = 24 * inv6 * (2 * inv6 - 1)
    # A coordinate rounding enters the twelfth power of 1 / distance.
    atol = tolerance(device, 1e-12, 24 * inv6 * (2 * inv6 + 1) * 12 * largest / distance)
    np.testing.assert_allclose(frame.meta["stress"], [xx, 0, 0, 0, 0, 0], rtol=1e-9, atol=atol)
