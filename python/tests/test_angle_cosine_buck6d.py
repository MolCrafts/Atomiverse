"""Periodic MOF-FF bends and explicit endpoint terms on a local Frame."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

_XYZ = np.array([[9.125, 0.25, 1.25], [0.25, 9.75, 0.5], [1.5, 0.125, 9.75]])


def _frame(xyz=_XYZ, types=(0, 0, 1)):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    if types is not None:
        atoms.insert("type_id", np.array(types, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([index], dtype=np.uint64))
    frame["angles"] = angles
    return frame


def _term(*, smooth=1):
    diagonal = (71, 2.1, 5, 2, 3.2)
    mixed = (1030, 3.061, 457.179, 4.521, 3.2)
    return atv.potentials.angle.CosineBuck6D(
        [2.75],
        [3],
        [np.deg2rad(37)],
        {(0, 0): diagonal, (1, 1): diagonal, (1, 0): mixed},
        smooth=smooth,
    )


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
def test_run_periodic_angle(driver):
    frame = _frame()
    run = driver(device="cpu", units="lj")
    run.set_neighbor(atv.neighbor.NeighborList(3.2, 0.3))
    run.set_evaluator(_term())
    if driver is atv.md.MD:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)
    # AngleCosineBuck6D.LaunchMatchesPeriodicBendAndEndpointTerms pins the full result.
    np.testing.assert_allclose(frame.meta["energy"], 4.164595265965403, rtol=1e-8, atol=0)
    assert np.shape(frame.meta["stress"]) == (6,)
    for key in ("fx", "fy", "fz"):
        assert np.asarray(frame["atoms"][key]).shape == (3,)


def _evaluate(frame, term, cutoff=3.2):
    run = atv.Evaluate(device="cpu", units="lj")
    if cutoff is not None:
        run.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    run.set_evaluator(term)
    run.run(frame)


@pytest.mark.parametrize("cutoff", [None, 3.1])
def test_evaluate_requires_neighbor_coverage(cutoff):
    with pytest.raises(RuntimeError, match=r"neighbor|Neighbor|cutoff"):
        _evaluate(_frame(), _term(), cutoff=cutoff)


@pytest.mark.parametrize("types", [None, (0, 0, 2)])
def test_evaluate_requires_endpoint_types(types):
    with pytest.raises((RuntimeError, ValueError), match="type"):
        _evaluate(_frame(types=types), _term())


@pytest.mark.parametrize("row", [1, 2])
def test_evaluate_rejects_collapsed_geometry(row):
    xyz = _XYZ.copy()
    xyz[row] = xyz[0]
    with pytest.raises(RuntimeError, match=r"leg|coincident"):
        _evaluate(_frame(xyz), _term())


def test_constructor_preserves_inputs():
    term = _term(smooth=0.75)
    assert term.K == [2.75] and term.n == [3] and term.phase == [np.deg2rad(37)]
    assert term.coeffs[1, 0] == [1030, 3.061, 457.179, 4.521, 3.2]
    assert term.smooth == 0.75 and not term.energy_shift and term.cutoff == 3.2
    with pytest.raises(AttributeError):
        term.smooth = 1


@pytest.mark.parametrize(
    "row", [(1, 0, 1, 1, 1), (1, 1, 1, -1, 1), (1, 1, 1, 1, 0), (np.nan, 1, 1, 1, 1), (1, 1, np.inf, 1, 1)]
)
def test_constructor_rejects_invalid_endpoint_row(row):
    with pytest.raises(ValueError, match="finite rows"):
        atv.potentials.angle.CosineBuck6D([1], [1], [0], {(0, 0): row})


def test_constructor_rejects_duplicate_unordered_pair():
    row = (1, 1, 1, 1, 1)
    with pytest.raises(ValueError, match="unordered"):
        atv.potentials.angle.CosineBuck6D([1], [1], [0], {(0, 0): row, (1, 1): row, (0, 1): row, (1, 0): row})
