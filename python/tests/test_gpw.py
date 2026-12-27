"""Frame and result ownership at the periodic GPW boundary."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")

from atomiverse import gpw
from atomiverse.gpw import GpwDft, Kind

BASIS = "DZV-GTH-PADE"
PP = "GTH-PBE-q1"


def hydrogen(numbers=(1, 1), box=True, shift=0.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.meta["energy"] = 42.0
    atoms = molpy.Block()
    n = len(numbers)
    for axis, pos in zip("xyz", ([2.8 + shift, 3.5], [2.7, 3.0], [2.3, 2.6])):
        atoms.insert(axis, np.array(pos[:n]))
        atoms.insert("f" + axis, np.full(n, 7.0))
    atoms.insert("mass", np.full(n, 1.008))
    if numbers[0] is not None:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    if box:
        frame.box = molpy.Box.cube(6.0)
    return frame


@pytest.fixture
def h():
    return Kind(1, BASIS, PP)


def test_constructor(h):
    assert h.atomic_number == 1
    assert GpwDft([h], 80, "PBEsol").xc == "PBEsol"
    for z, basis, pp in [
        (0, BASIS, PP),
        (257, BASIS, PP),
        (1, "bad", PP),
        (1, BASIS, "bad"),
    ]:
        with pytest.raises((ValueError, RuntimeError)):
            Kind(z, basis, pp)
    for kinds, cutoff, xc in [
        ([], 80, "PBE"),
        ([h, h], 80, "PBE"),
        ([h], 0, "PBE"),
        ([h], 80, "PBE0"),
    ]:
        with pytest.raises(ValueError):
            GpwDft(kinds, cutoff, xc)
    for options in (
        dict(tol=np.nan),
        dict(max_iter=0),
        dict(diis_depth=-1),
        dict(eps_default=1),
    ):
        with pytest.raises(ValueError):
            GpwDft([h], 80, "PBE", **options)


def test_build_requires_cell_and_mapped_species(h):
    method = GpwDft([h], 80, "PBE")
    skew = hydrogen()
    skew.box = molpy.Box(
        molpy.core.Cell.matrix([[6.0, 0.1, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]])
    )
    for frame, reason in [
        (hydrogen(box=False), "box"),
        (skew, "orthorhombic"),
        (hydrogen((None, None)), "atomic_number"),
        (hydrogen((8, 1)), "Kind"),
    ]:
        with pytest.raises((RuntimeError, ValueError, IndexError), match=reason):
            method.build(frame)
        assert frame.meta["energy"] == 42.0


def test_rebuild_infers_occupations(h):
    method = GpwDft([h], 80, "PBE")
    frame = hydrogen()
    for call in (method.run, method.forces):
        with pytest.raises(RuntimeError, match="build"):
            call(frame)
    method.build(frame)
    odd = hydrogen((1,))
    with pytest.raises(ValueError, match="changed"):
        method.run(odd)
    with pytest.raises(ValueError, match="even"):
        method.build(odd)
    with pytest.raises(RuntimeError, match="build"):
        method.forces(frame)


def test_run_preserves_forces_and_returns_snapshot(h):
    method = GpwDft([h], 80, "PBEsol")
    frame = hydrogen()
    method.build(frame)
    result = method.run(frame)
    energy = result.e_total
    assert result.converged and result.iters > 0
    assert frame.meta["energy"] == pytest.approx(energy * 27.211386245988)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [7.0, 7.0])
    assert method.run(hydrogen(shift=0.1)).e_total != energy
    assert result.e_total == energy
    with pytest.raises(AttributeError):
        result.e_total = 0


def test_forces_publishes_and_owns_array(h):
    method = GpwDft([h], 80, "PBEsol")
    frame = hydrogen()
    method.build(frame)
    forces = method.forces(frame)
    saved = forces.copy()
    assert forces.shape == (2, 3)
    assert frame.meta["energy"] == pytest.approx(
        method.last_result.e_total * 27.211386245988
    )
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(frame["atoms"]["f" + axis], forces[:, i])
    np.testing.assert_allclose(frame["atoms"]["x"], [2.8, 3.5])
    np.testing.assert_array_equal(frame["atoms"]["mass"], [1.008, 1.008])
    assert not np.allclose(method.forces(hydrogen(shift=0.1)), saved)
    np.testing.assert_array_equal(forces, saved)


def test_forces_nonconvergence_does_not_publish(h):
    method = GpwDft([h], 80, "PBE", max_iter=1)
    frame = hydrogen()
    method.build(frame)
    with pytest.raises(RuntimeError, match="did not converge"):
        method.forces(frame)
    assert frame.meta["energy"] == 42.0
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [7.0, 7.0])


def test_concurrent_run_and_forces_match_serial(h):
    frame = hydrogen()
    method = GpwDft([h], 80, "PBE", max_iter=20)
    method.build(frame)
    expected = method.forces(frame)
    energy = method.last_result.e_total
    start = Barrier(6, timeout=5)

    def solve(with_forces):
        frame = hydrogen()
        method = GpwDft([h], 80, "PBE", max_iter=20)
        method.build(frame)
        start.wait()
        if with_forces:
            forces = method.forces(frame)
            np.testing.assert_allclose(forces, expected, rtol=1e-12, atol=1e-12)
            result = method.last_result
        else:
            result = method.run(frame)
        assert result.converged
        assert result.e_total == pytest.approx(energy, abs=1e-12)

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        list(pool.map(solve, [False, True] * 9))


@pytest.mark.parametrize(
    "method_type", [GpwDft] + ([gpw.CudaGpwDft] if hasattr(gpw, "CudaGpwDft") else [])
)
@pytest.mark.parametrize(
    "scale,c6", [(0.75, 5), (0.75e-160, 5e160), (0.75e160, 5e-160)]
)
def test_run_d2_includes_translated_cutoff_pair(h, method_type, scale, c6):
    from atomiverse.pw import D2

    frame = hydrogen()
    frame.box = molpy.Box.cube(5.0)
    for axis in "yz":
        frame["atoms"][axis][:] = 2.0
    model = D2(scale=scale, cutoff_bohr=1.8897261245650618, elements={1: (c6, 1.9)})
    method = method_type([h], 80, "PBEsol", dispersion=model)
    method.build(frame)
    for origin in (1.0625, 1.3125):
        frame["atoms"]["x"][:] = [origin, origin + 1.0]
        result = method.run(frame)
        assert result.converged
        assert result.e_disp == pytest.approx(-1.7707651014483483e-6, rel=1e-12)


@pytest.mark.parametrize(
    "method_type", [GpwDft] + ([gpw.CudaGpwDft] if hasattr(gpw, "CudaGpwDft") else [])
)
def test_run_d2_rejects_frame_overflow(h, method_type):
    from atomiverse.pw import D2

    frame = hydrogen()
    frame["atoms"]["x"][1] = 3.4
    model = D2(scale=1, cutoff_bohr=3, elements={1: (1.6e308, 0.2)})
    method = method_type([h], 80, "PBEsol", dispersion=model)
    method.build(frame)
    with pytest.raises(RuntimeError, match="GPW D2"):
        method.run(frame)
    assert frame.meta["energy"] == 42.0


@pytest.mark.parametrize(
    "method_type", [GpwDft] + ([gpw.CudaGpwDft] if hasattr(gpw, "CudaGpwDft") else [])
)
def test_stress_d2_mask_and_dispersion_snapshot(h, method_type):
    """CP2K 2026.2, regressions/gpw/d2 on and off, in atomic units."""
    from atomiverse.pw import D2

    frame = hydrogen()
    bohr = 1 / 1.8897261245650618
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12, 11, 10]) * bohr))
    for axis, positions in zip("xyz", ([5.45, 6.55], [5.15, 5.65], [4.4, 4.8])):
        frame["atoms"][axis][:] = np.array(positions) * bohr
    opts = dict(tol=1e-10, eps_default=1e-10, max_iter=200)
    bare = method_type([h], 80, "PBEsol", **opts)
    bare.build(frame)
    off = bare.run(frame)
    assert off.converged and off.e_disp == 0
    model = D2(scale=0.75, cutoff_bohr=16, elements={1: (5, 1.9)})
    method = method_type(
        [h], 80, "PBEsol", dispersion=model, stress_axes=(True, False, False), **opts
    )
    method.build(frame)
    result = method.run(frame)
    assert result.converged
    assert result.e_total == pytest.approx(-1.158402818256711, abs=5e-6)
    assert result.e_disp == pytest.approx(-0.00001771699841, abs=1e-9)
    assert result.e_total - off.e_total == pytest.approx(result.e_disp, abs=1e-9)
    hartree = 27.211386
    forces = method.forces(frame)
    assert forces[0, 0] * bohr / hartree == pytest.approx(0.201425144514393, abs=5e-5)
    xx, *masked = method.stress(frame)
    assert xx * bohr**3 / hartree == pytest.approx(0.00017636871887680928, abs=5e-5)
    assert masked == [0.0] * 5
    assert method.last_result.e_disp == result.e_disp
