"""Public RESP fits on a molpy Frame."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "RHF"), reason="requires HF")


def test_fit_potential():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electron"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 1.0]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    grid = [[-1.0, 0.0, 0.0]]
    volts = [0.1 * 27.211386245988]
    q = atv.scf.RESPCharges().fit_potential(volts, grid, frame, q_tot=0.0)
    both = atv.scf.RESPCharges(ihfree=False).fit_potential(volts, grid, frame, 0.0)
    assert 0 < both[0] < q[0] < 0.2
    assert sum(q) == pytest.approx(0.0, abs=1e-10)
    assert atv.scf.RESPCharges(qwt=0.0).fit_potential(volts, grid, frame, 0.0) == pytest.approx([0.2, -0.2])
    with pytest.raises(ValueError, match="qwt"):
        atv.scf.RESPCharges(-1.0)
    with pytest.raises(ValueError, match="probe"):
        atv.scf.RESPCharges().fit_potential([], grid, frame, 0.0)


def _frame(numbers, positions, maps, charges=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for k, col in zip("xyz", np.array(positions).T, strict=True):
        atoms.insert(k, col.astype(float))
    if charges is not None:
        atoms.insert("charge", np.asarray(charges, dtype=float))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    if maps is not None:
        resp = molpy.Block()
        for key, data in zip(("group_1", "frozen_1", "group_2", "frozen_2"), maps, strict=True):
            resp.insert(key, np.asarray(data, dtype=np.int32))
        frame["resp"] = resp
    return frame


def _samples(positions, charges):
    sites = [tuple(round(x * 1.8897261245650618, 7) for x in r) for r in positions]
    samples = []
    for site in sites:
        for j in range(3):
            for s in (-4.0, 4.0):
                point = [x + (s if i == j else 0.0) for i, x in enumerate(site)]
                ds = [math.dist(point, b) for b in sites]
                if min(ds) > 2.9:
                    samples.append([sum(q / d for q, d in zip(charges, ds, strict=True)), *point])

    def records(rows):
        return np.array([[float(f"{x:16.7E}") for x in row] for row in rows])

    data = records(samples)
    return (
        records(sites) / 1.8897261245650618,
        (data[:, 0] * 27.211386245988).tolist(),
        (data[:, 1:] / 1.8897261245650618).tolist(),
    )


# AmberTools 26.0 resp (SHA256 1a405c173ccf561987e2317e61412c9fa4a5c1291d9a3855f07674a6095d964e).
# nmol=1, irstrnt=1, ihfree=1, iqopt=1 then 2 with stage-one -t as -q,
# qwt=.0005 then .001. Reference rows are the two 8F10.6 -t outputs in e.
# The point charges below generate the E16.7 ESP samples, not initial charges.
@pytest.mark.parametrize(
    "numbers,positions,charges,total,maps,reference",
    [
        pytest.param(
            [6, 6, 8, 1, 1, 1, 1, 1, 1],
            [
                (0, 0, 0),
                (1.52, 0, 0),
                (2.02, 1.33, 0),
                (-0.36, 1.03, 0),
                (-0.36, -0.51, 0.89),
                (-0.36, -0.51, -0.89),
                (1.89, -0.51, 0.89),
                (1.89, -0.51, -0.89),
                (2.98, 1.29, 0),
            ],
            [-0.18, 0.15, -0.65, 0.05, 0.06, 0.07, 0.03, 0.04, 0.43],
            0,
            # ivary = 9 zeros, then 0,0,-99,0,4,4,0,7,-99
            [[0] * 9, [0] * 9, [0, 0, 0, 4, 4, 4, 7, 7, 0], [0, 0, 1, 0, 0, 0, 0, 0, 1]],
            [
                [-0.016609, -0.023713, -0.555149, -0.00383, 0.023896, 0.033896, 0.074086, 0.084086, 0.383339],
                [-0.007231, -0.031793, -0.555149, 0.015313, 0.015313, 0.015313, 0.082447, 0.082447, 0.383339],
            ],
            id="ethanol",
        ),
        pytest.param(
            [6, 6, 8, 8, 1, 1, 1],
            [
                (0.630, 0.112, 0.026),
                (-0.865, -0.148, -0.038),
                (-1.207, -1.337, 0.215),
                (-1.574, 0.854, -0.333),
                (1.148, -0.523, -0.699),
                (1.004, -0.115, 1.029),
                (0.863, 1.157, -0.201),
            ],
            [-0.27, 0.66, -0.8, -0.77, 0.05, 0.06, 0.07],
            -1,
            # ivary = 0,0,0,3,0,0,0, then 0,-99,-99,-99,0,5,5
            [[0, 0, 3, 3, 0, 0, 0], [0] * 7, [0, 0, 0, 0, 5, 5, 5], [0, 1, 1, 1, 0, 0, 0]],
            [
                [0.030873, 0.407462, -0.699972, -0.699972, -0.032549, -0.018518, 0.012677],
                [0.015975, 0.407462, -0.699972, -0.699972, -0.007831, -0.007831, -0.007831],
            ],
            id="acetate",
        ),
    ],
)
def test_fit_two_stage(numbers, positions, charges, total, maps, reference):
    sites, values, grid = _samples(positions, charges)
    frame = _frame(numbers, sites, maps)
    first, second = atv.scf.RESPCharges().fit_two_stage(values, grid, frame, q_tot=total)
    np.testing.assert_allclose([first, second], reference, rtol=0, atol=1e-6)
    for stage, labels in [(first, maps[0]), (second, maps[2])]:
        assert abs(sum(stage) - total) < 1e-10
        for label in set(labels) - {0}:
            assert np.ptp(np.array(stage)[np.array(labels) == label]) < 1e-10
    for i, frozen in enumerate(maps[3]):
        if frozen:
            assert abs(second[i] - round(first[i], 6)) < 1e-10


def test_fit_two_stage_harmonic_cutoff():
    # An equidistant probe sees only the total. The harmonic minimum preserves
    # the neutral seed, while the hyperbolic minimum is zero on both sites.
    # A distant probe keeps its Gram entries small relative to the tiny weight.
    seed = [0.12345625, -0.12345625]
    sites = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    frame = _frame([6, 6], sites, [[0, 0]] * 4, seed)
    grid = [[0.0, 10000.0, 0.0]]
    fit = atv.scf.RESPCharges(qwt=1e-11)
    first, second = fit.fit_two_stage([0.0], grid, frame, 0.0, second_qwt=1e-11)
    np.testing.assert_allclose(first, seed, rtol=0, atol=1e-10)
    np.testing.assert_allclose(second, [0.123456, -0.123456], rtol=0, atol=1e-10)
    above = fit.fit_two_stage([0.0], grid, frame, 0.0, second_qwt=1.01e-11)
    np.testing.assert_allclose(above[1], 0.0, rtol=0, atol=1e-10)
    independent = _frame([6, 6], sites, None, seed)
    np.testing.assert_allclose(fit.fit_potential([0.0], grid, independent, 0.0), 0.0, rtol=0, atol=1e-10)
    with pytest.raises(RuntimeError, match="Singular"):
        fit.fit_two_stage([0.0], grid, frame, 0.0, second_qwt=0.0)


def test_fit_two_stage_invalid_data():
    fit = atv.scf.RESPCharges()

    def check(maps, charges=None, weight=0.001):
        frame = _frame([8, 1], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], maps, charges)
        return fit.fit_two_stage([0.02], [[-1.0, 0.0, 0.0]], frame, 0.0, second_qwt=weight)

    zero = [0, 0]
    maps = [zero] * 4
    with pytest.raises(ValueError, match="resp"):
        check(None)
    with pytest.raises(ValueError, match="resp"):
        check([[0]] * 4)
    bad = _frame([8, 1], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], None)
    block = molpy.Block()
    for key in ("group_1", "frozen_1", "group_2", "frozen_2"):
        block.insert(key, np.zeros(2, dtype=float if key == "group_1" else np.int32))
    bad["resp"] = block
    with pytest.raises(RuntimeError, match=r"group_1|i32"):
        fit.fit_two_stage([0.02], [[-1.0, 0.0, 0.0]], bad, 0.0)
    with pytest.raises(ValueError, match=r"atoms\.charge"):
        check([zero, [1, 0], zero, zero])
    with pytest.raises(ValueError, match="finite"):
        check(maps, [np.nan, 0.0])
    with pytest.raises(ValueError, match="second_qwt"):
        check(maps, weight=np.inf)
    with pytest.raises(ValueError, match="binary"):
        check([zero, zero, zero, [0, 2]])
    with pytest.raises(ValueError, match="nonnegative"):
        check([[-1, 0], zero, zero, zero])
    with pytest.raises(ValueError, match="frozen"):
        check([zero, zero, [2, 2], [0, 1]])
    first, second = check([zero, [1, 0], zero, [1, 1]], [0.125, -0.1])
    np.testing.assert_allclose([first, second], [[0.125, -0.125]] * 2, rtol=0, atol=1e-10)
