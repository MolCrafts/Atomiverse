"""Laboratory and peculiar velocity coupling in MD.run."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 2025.7.22.4.0, periodic 8^3 LJ prism, unit masses, positions and
# peculiar velocities below. Initialize lab v_i = c_i + 4*(r_j/8 - (i==j)/2).
# Shifted lj/cut 1 1 2.5, no tail, neighbor .3 bin every 1 delay 0 check yes.
# dt .002, fix deform 1 axis erate .5 remap v flip yes units box, nvt/sllod
# temp 1 1 .1 tchain M tloop 1 psllod no/yes. Fresh run k start 0 stop 7 post no.
# Rows: axis (x y z yz xz xy), no/yes, M (1,3), k (1,7). Columns: extract_box
# lx ly lz yz xz xy, gather_atoms x-lo and v, atom variable v_i-4*(s_j-offset)
# with the other components unchanged, total pe, gather_atoms f, negative
# thermo pxx pyy pzz pyz pxz pxy (norm no). Atom triples in tag order.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/sllod_psllod.npy").reshape(6, 2, 2, 2, 49)


def test_psllod_is_read_only():
    bath = atv.md.integrator.NvtSllod(1, 0.1, 0.002, 0.5, 0)
    assert bath.psllod is False
    with pytest.raises(AttributeError):
        bath.psllod = True


@pytest.fixture
def sim():
    sim = atv.md.MD(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
    return sim


@pytest.mark.parametrize("n_atoms", [1])
@pytest.mark.parametrize("psllod", [False, True])
def test_run_free_particle_extension(sim, argon_frame, psllod):
    dt, rate = 0.002, 0.5
    argon_frame.box = molpy.Box.cube(8.0)
    atoms = argon_frame["atoms"]
    for axis, position in zip("xyz", (6.0, 2.0, 4.0), strict=True):
        atoms[axis] = np.array([position])
        atoms["v" + axis] = np.zeros(1)
    sim.set_integrator(atv.md.integrator.NvtSllod(1, 0.1, dt, rate, 0, tchain=3, psllod=psllod))
    sim.run(argon_frame, 1)
    # No thermostat degrees of freedom. Both half-kicks use the old edge.
    # p-SLLOD scales the initial lab vx=1 twice. Plain SLLOD starts at cx=0,
    # then the drift gives cx=-rate*dt for the second kick.
    expected = (1 - rate * dt / 2) ** 2 if psllod else 1 + (rate * dt) ** 2 / 2
    assert argon_frame["atoms"]["vx"][0] == pytest.approx(expected, rel=0, abs=1e-12)


@pytest.mark.parametrize("direction", range(6), ids=["x", "y", "z", "yz", "xz", "xy"])
@pytest.mark.parametrize("links", [1, 3])
@pytest.mark.parametrize("steps", [1, 7])
@pytest.mark.parametrize("mode", [True, False, None], ids=["p", "plain", "default"])
def test_run_psllod(sim, direction, links, steps, mode, tmp_path):
    i, j = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))[direction]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    xyz = np.array([[2, 2.1, 2], [3.2, 2.3, 2.15], [5, 5.1, 5.25]])
    c = np.array([[0.17, -0.21, 0.32], [-0.23, 0.11, 0.18], [0.27, -0.31, 0.16]])
    for axis, r, v in zip("xyz", xyz.T, c.T, strict=True):
        atoms.insert(axis, r.copy())
        atoms.insert("v" + axis, v.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    frame["atoms"] = atoms
    options = {} if mode is None else {"psllod": mode}
    bath = atv.md.integrator.NvtSllod(1, 0.1, 0.002, 0.5, direction, tchain=links, **options)
    assert bath.psllod is bool(mode)
    sim.set_integrator(bath)
    path = tmp_path / str(mode)
    sim.set_pressure_series(path, 1, 1, direction)
    sim.run(frame, steps)

    row = _PINS[direction, int(bool(mode)), links // 2, steps // 7]
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
    r, v, force = (np.column_stack([atoms[p + k] for k in "xyz"])[order] for p in ("", "v", "f"))
    h = np.asarray(frame.box.matrix)
    ref_h = np.diag(row[:3])
    ref_h[[1, 0, 0], [2, 2, 1]] = row[3:6]
    c = v.copy()
    c[:, i] -= 4 * (np.linalg.solve(h, r.T)[j] - (0.5 if i == j else 0))
    pressure = np.loadtxt(path)[-1]
    assert pressure[0] == steps
    for actual, expected in (
        (h, ref_h),
        (r, row[6:15].reshape(3, 3)),
        (v, row[15:24].reshape(3, 3)),
        (c, row[24:33].reshape(3, 3)),
        (pressure[2:8], row[43:]),
    ):
        np.testing.assert_array_less(
            abs(actual - expected), np.where(expected == 0, 1e-10, 1e-8 * np.maximum(1, abs(expected)))
        )
    actual = np.r_[frame.meta["energy"], force.ravel()]
    expected = row[33:43]
    np.testing.assert_array_less(abs(actual - expected), np.where(expected == 0, 1e-10, 1e-8 * abs(expected)))

    plain = _PINS[direction, 0, links // 2, steps // 7, 15:24].reshape(3, 3)
    if mode and i == j:
        assert np.max(abs(plain[:, i] - v[:, i])) > 1e-4
    elif i != j:
        np.testing.assert_allclose(plain, v, atol=1e-12, rtol=0)
