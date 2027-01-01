"""Periodic site volumes through the public molpy boundary."""

from itertools import permutations

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse import units
from atomiverse._binding import _cpp
from atomiverse.md import VoronoiVolume


def snapshot(points, lengths=(10, 4, 4), style="metal"):
    frame = molpy.Frame()
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.asarray(points, dtype=float).T, strict=False):  # one test leaves out z
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    if lengths is not None:
        frame.box = molpy.Box.ortho(lengths)
    units.annotate(frame, style)
    return frame


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def method(request):
    return VoronoiVolume(device=request.param)


def test_device_selection():
    method = VoronoiVolume()
    assert isinstance(method, VoronoiVolume)
    assert isinstance(method._cpp, _cpp.VoronoiVolume)
    with pytest.raises(ValueError, match="Unknown device"):
        VoronoiVolume(device="unknown")
    if not hasattr(_cpp, "_CudaMD"):
        with pytest.raises(ValueError, match=r"CUDA binding .* unavailable"):
            VoronoiVolume(device="cuda")


def test_volumes_follow_input_rows(method):
    points = np.array([[0, 2, 2], [2, 2, 2], [5, 2, 2]])
    expected = np.array([56, 40, 64])
    for order in permutations(range(3)):
        rows = list(order)
        frame = snapshot(points[rows])
        volumes = method.volumes(frame)
        assert len(volumes) == 3 and min(volumes) > 0
        np.testing.assert_allclose(volumes, expected[rows], rtol=0, atol=1e-9)
        np.testing.assert_allclose(sum(volumes), 160, rtol=1e-10, atol=0)
        for axis, values in zip("xyz", points[rows].T, strict=True):
            np.testing.assert_array_equal(np.asarray(frame["atoms"][axis]), values)


def test_volumes_periodic_images_in_nanometers(method):
    frame = snapshot([[1, 0, 0], [0.2, -0.4, 0], [0.5, 0, 0.4]], [1, 0.4, 0.4], "nano")
    np.testing.assert_allclose(method.volumes(frame), [56, 40, 64], rtol=0, atol=1e-9)
    assert frame.meta["units_style"] == "nano"
    np.testing.assert_array_equal(np.asarray(frame["atoms"]["x"]), [1, 0.2, 0.5])
    np.testing.assert_allclose(frame.box.lengths, [1, 0.4, 0.4])


def test_volumes_single_site(method):
    assert method.volumes(snapshot([[1, 2, 3]])) == pytest.approx([160])


def test_volumes_reject_invalid_geometry(method):
    with pytest.raises(ValueError, match="empty frame"):
        method.volumes(snapshot(np.empty((0, 3))))
    with pytest.raises(ValueError, match="box edges"):
        method.volumes(snapshot([[0, 0, 0]], None))
    frame = snapshot([[0, 0, 0]])
    frame.box = molpy.Box.ortho([10, 4, 4], pbc=[True, True, False])
    with pytest.raises(RuntimeError, match="periodicity"):
        method.volumes(frame)
    frame.box = molpy.Box.cube(4, origin=[1, 0, 0])
    with pytest.raises(RuntimeError, match="nonzero box origin"):
        method.volumes(frame)
    frame.box = molpy.Box.from_lengths_tilts([4, 4, 4], [0.2, 0, 0])
    with pytest.raises(ValueError, match="orthorhombic"):
        method.volumes(frame)


@pytest.mark.parametrize(
    "points, row",
    [
        ([[0, 0, 0], [np.nan, 0, 0]], 1),
        ([[0, np.inf, 0]], 0),
        ([[0, 0, 0], [1, 0, 0], [0, 0, -np.inf]], 2),
    ],
)
def test_volumes_reject_nonfinite_coordinates(method, points, row):
    with pytest.raises(ValueError, match=rf"coordinates must be finite at row {row}$"):
        method.volumes(snapshot(points))


def test_volumes_require_coordinates(method):
    with pytest.raises(RuntimeError, match=r"atoms\.z"):
        method.volumes(snapshot([[1, 2]]))


@pytest.mark.parametrize("x0, x1", [(0, 1e-6), (0, 1.0000000001e-6), (0, -1.0000000001e-6), (0.1, -29.900001)])
def test_volumes_split_sites_at_or_above_coincidence_cutoff(method, x0, x1):
    frame = snapshot([[x0, 0, 0], [x1, 0, 0]])
    np.testing.assert_allclose(method.volumes(frame), [80, 80], rtol=1e-9, atol=0)


@pytest.mark.parametrize("distance", [0, 10, 5e-7, 0.9999999999e-6, -0.9999999999e-6])
def test_volumes_reject_coincident_images(method, distance):
    with pytest.raises(RuntimeError, match=r"coincident sites \(rows 0, 1\)"):
        method.volumes(snapshot([[0, 0, 0], [distance, 0, 0]]))
