"""MD.run continuation with engineering strain and delayed shear flips."""

from itertools import product
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 2025.7.22.4.0. Periodic lj prism, unit mass, input below with
# v = c + Hdot @ s + lodot. lj/cut 2.5 shifted, no tail, neighbor .3 bin,
# every 1 delay 0 check no/yes. fix deform 1 <dir> erate ±1 remap v flip yes
# units box, nvt/sllod temp 1 1 .1 tchain M tloop 1 psllod no. Fresh instance
# per "run k start 0 stop 7 post no", thermo_modify norm no. Rows in order
# direction, sign, links, check, k=1..7. extract_box lx ly lz yz xz xy,
# gather_atoms x-lo, v, image (tag-major triples), PE, f, extract_fix vector
# eta and eta_dot padded together to six entries.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/sllod_continuation.npy").reshape(
    6, 2, 2, 2, 7, 49
)
_AXES = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_DT = 1 / 512


def _deck(direction, rate, links, reuse):
    i, j = _AXES[direction]
    h = np.diag([10.0, 8.0, 8.0])
    s = np.array([[0.25, 0.26, 0.25], [0.37, 0.28, 0.27], [0.60, 0.63, 0.625]])
    c = np.array([[0.17, -0.21, 0.32], [-0.23, 0.11, 0.18], [0.27, -0.31, 0.16]])
    if i != j:
        h[i, j] = rate * (h[i, i] / 2 - 2 * _DT * h[j, j])
        if direction == 3:
            h[0, 1] = 0.75
        s[2, j] = 1 - (0.004 if reuse else 0.002) / h[j, j]
        c[2, j] = 0.6
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts(h.diagonal().tolist(), [h[0, 1], h[0, 2], h[1, 2]])
    atoms = molpy.Block()
    for k, r, v in zip("xyz", h @ s.T, c.T, strict=True):
        atoms.insert(k, r.copy())
        atoms.insert("v" + k, v.copy())
        atoms.insert("i" + k, np.array([0, -1 if k == "y" else 1, 0], dtype=np.int32))
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    frame["atoms"] = atoms
    sim = atv.md.MD(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3 if reuse else 0))
    sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
    sim.set_integrator(atv.md.integrator.NvtSllod(1, 0.1, _DT, rate, direction, links))
    return sim, frame, c


def _check_state(frame, row, direction, rate):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
    r, v, images, forces = [np.column_stack([atoms[p + k] for k in "xyz"])[order] for p in ("", "v", "i", "f")]
    h = np.asarray(frame.box.matrix)
    ref_h = np.diag(row[:3])
    ref_h[[1, 0, 0], [2, 2, 1]] = row[3:6]
    ref_r, ref_v, ref_images = row[6:33].reshape(3, 3, 3)
    np.testing.assert_array_equal(images, ref_images)
    i, j = _AXES[direction]

    def peculiar(cell, positions, velocities):
        fraction = np.linalg.solve(cell, positions.T)[j]
        c = velocities.copy()
        c[:, i] -= rate * (10 if j == 0 else 8) * (fraction - (0.5 if i == j else 0))
        return c

    for actual, expected in (
        (h, ref_h),
        (r, ref_r),
        (v, ref_v),
        (r + images @ h.T, ref_r + ref_images @ ref_h.T),
        (peculiar(h, r, v), peculiar(ref_h, ref_r, ref_v)),
    ):
        np.testing.assert_array_less(
            abs(actual - expected), np.where(expected == 0, 1e-10, 1e-8 * np.maximum(1, abs(expected)))
        )
    expected = row[33:43]
    actual = np.r_[frame.meta["energy"], forces.ravel()]
    np.testing.assert_array_less(abs(actual - expected), np.where(expected == 0, 1e-10, 1e-8 * abs(expected)))


@pytest.mark.parametrize("direction,rate,links,reuse", list(product(range(6), (-1, 1), (1, 3), (False, True))))
@pytest.mark.parametrize("chunks", [(7,), (0, 2, 1, 0, 1, 3), (1,) * 7], ids=["whole", "split", "single"])
def test_run_sllod(direction, rate, links, reuse, chunks):
    sim, frame, c = _deck(direction, rate, links, reuse)
    rows = _PINS[direction, int(rate > 0), links // 2, int(reuse)]
    step = 0
    for count in chunks:
        sim.run(frame, count)
        step += count
        if step:
            _check_state(frame, rows[step - 1], direction, rate)
        else:
            np.testing.assert_array_equal(np.column_stack([frame["atoms"]["v" + k] for k in "xyz"]), c)


@pytest.mark.parametrize("field", ["y", "vx"])
def test_run_remeasures_edited_peculiar_energy(field):
    sim, frame, _ = _deck(5, 1, 1, True)
    # Three noninteracting unit masses, initially following the stream.
    for key, values in zip("xyz", ([3, 6, 9], [2, 4, 6], [2, 4, 6]), strict=True):
        frame["atoms"][key] = np.array(values, dtype=float)
        frame["atoms"]["v" + key] = np.zeros(3)
    sim.run(frame, 1)
    x = frame["atoms"]["x"][0]
    edited = frame["atoms"][field].copy()
    edited[0] += 0.5
    frame["atoms"][field] = edited
    sim.run(frame, 0)
    sim.run(frame, 1)
    # At K=0 the first step leaves xi=-dt/tau². The next quarter kick
    # sees 2K=0.25 and Q=6*tau². With cy=0, Gc vanishes in xy shear.
    xi = (-_DT + _DT / 4 * (0.25 / 6 - 1)) / 0.1**2
    cx = (-0.5 if field == "y" else 0.5) * np.exp(-xi * _DT / 2)
    np.testing.assert_allclose(frame["atoms"]["x"][0], x + _DT * (frame["atoms"]["y"][0] + cx), rtol=0, atol=1e-12)
    assert frame.box.matrix[0][1] == pytest.approx(5, abs=1e-12)


def test_run_edit_wraps_deferred_crossing_before_pending_flip():
    sim, frame, _ = _deck(5, 1, 3, True)
    # Cross y during list reuse, one step before the xy flip.
    frame["atoms"]["y"] = frame["atoms"]["y"] + [0, 0, 0.002]
    sim.run(frame, 3)
    atoms = frame["atoms"]
    h = np.asarray(frame.box.matrix)
    assert h[0, 1] > 5 and atoms["y"][2] > 8
    r = np.array([atoms[k][2] for k in "xyz"])
    cx = atoms["vx"][2] - r[1]  # R = 1
    atoms["vx"] = atoms["vx"] + [0.5, 0, 0]
    sim.run(frame, 0)
    atoms = frame["atoms"]
    np.testing.assert_array_equal(frame.box.matrix, h)
    assert 0 <= atoms["y"][2] < 8
    assert atoms["vx"][2] - atoms["y"][2] == pytest.approx(cx, abs=1e-12)
    wrapped, image = (np.array([atoms[p + k][2] for k in "xyz"]) for p in ("", "i"))
    np.testing.assert_allclose(wrapped + h @ image, r, rtol=0, atol=1e-12)
    sim.run(frame, 1)
    assert frame.box.matrix[0][1] == pytest.approx(-5 + 16 * _DT, abs=1e-12)


@pytest.mark.parametrize("field", ["cell", "mass"])
def test_run_rejects_incompatible_live_inputs(field):
    sim, frame, _ = _deck(5, 1, 3, True)
    sim.run(frame, 3)
    if field == "cell":
        original = frame.box
        frame.box = molpy.Box.cube(10.0)
    else:
        original = frame["atoms"]["mass"].copy()
        frame["atoms"]["mass"] = np.array([1.0, 2.0, 1.0])
    with pytest.raises(RuntimeError, match="fresh Frame"):
        sim.run(frame, 1)
    if field == "cell":
        frame.box = original
    else:
        frame["atoms"]["mass"] = original
    sim.run(frame, 1)
    _check_state(frame, _PINS[5, 1, 1, 1, 3], 5, 1)


def test_run_distinct_frame_restarts_strain_and_chain():
    sim, frame, _ = _deck(5, -1, 3, True)
    sim.run(frame, 3)
    _, fresh, _ = _deck(5, -1, 3, True)
    sim.run(fresh, 1)
    _check_state(fresh, _PINS[5, 0, 1, 1, 0], 5, -1)
