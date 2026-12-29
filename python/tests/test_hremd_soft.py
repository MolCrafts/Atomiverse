"""Fixed-temperature exchange with Beutler one-leg LJ and harmonic bonds."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH", "ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

# PATH brings NEIGHBOR through MINIMIZER. Replay additionally needs EVALUATE.
pytestmark = pytest.mark.skipif(not getattr(_cpp, "_has_evaluate", False), reason="needs ATV_BUILD_EVALUATE")

LAM = (0.2, 0.6, 1.0)
D = [(0.54, 0.72, 0), (0, 0, 1.3), (0.6, 0, 0.8)]


def ladder(lam=LAM):
    h = atv.path.HRemd(lam, 1.0, 0.002, 3, 11, 0.1, units="lj")
    h.set_evaluator(atv.potentials.pair.LJSoft(1.0, 1.0, 3.0, 0.5, 2.0))
    h.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.1]))
    h.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    return h


def walker(w, reverse=False, mass=1.0, kind=0, endpoint=1):
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(12.0)
    a = molpy.Block()
    order = [1, 0] if reverse else [0, 1]
    a.insert("tag", np.array([73, 11], np.int32)[order])
    a.insert("mass", np.array([mass, 1.0])[order])
    for j, axis in enumerate("xyz"):
        a.insert(axis, np.array([4 + D[w][j], 4.0])[order])
        a.insert("v" + axis, np.array([1.0 + 3 * w + j, -1.0 - 3 * w - j])[order])
        a.insert("i" + axis, np.array([1 + w + j, -1 - w - j], np.int32)[order])
        a.insert("f" + axis, np.full(2, 99.0))
    f["atoms"] = a
    b = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", endpoint), ("type_id", kind)):
        b.insert(key, np.array([value], np.uint64))
    f["bonds"] = b
    return f


def close(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        assert a == pytest.approx(e, rel=1e-8, abs=0.0 if e else 1e-10)


# 55-digit decimal evaluation of Beutler et al. CPL 222, 529 (1994), shifted at r=3.
# t=1/(r^6+(1-lambda)^2/2), U=4 lambda(t²-t-3^-12+3^-6)+2(r-1.1)^2.
# beta=1, displacements D. Each row gives the four totals, log ratio and probability.
TRIALS = [
    (
        0,
        0.001,
        True,
        [1, 0, 2],
        [
            0.24503396513637987,
            -0.306147455329224,
            -0.04413974486514333,
            2.5776474771197018,
            -2.5946212224474023,
            0.0746741556121755,
        ],
    ),
    (
        1,
        0.5,
        False,
        [1, 0, 2],
        [
            2.5776474771197018,
            0.025479441744238777,
            -0.14132138845139913,
            6.721598394997155,
            -3.9771500876818155,
            0.018738967725975386,
        ],
    ),
    (
        0,
        0.5,
        True,
        [0, 1, 2],
        [-0.04413974486514333, 2.5776474771197018, 0.24503396513637987, -0.306147455329224, 2.5946212224474023, 1.0],
    ),
]
# (slot, walker) -> pair, bond, -grad_73 U, d tensor F in xx yy zz xy xz yz order.
RESULTS = {
    (0, 1): (-0.12413974486514333, 0.08, [0, 0, -1.2113525817131283], [0, 0, -1.5747583562270668, 0, 0, 0]),
    (1, 0): (
        2.4976474771197017,
        0.08,
        [31.470383943161394, 41.9605119242152, 0],
        [16.994007329307152, 30.21156858543494, 0, 22.658676439076206, 0, 0],
    ),
    (2, 2): (0.005479441744238777, 0.02, [14.64, 0, 19.52], [8.784, 0, 15.616, 0, 11.712, 0]),
    (0, 0): (
        0.16503396513637988,
        0.08,
        [3.6444239773274187, 4.859231969769892, 0],
        [1.9679889477568062, 3.498647018234322, 0, 2.6239852636757415, 0, 0],
    ),
    (1, 1): (-0.386147455329224, 0.08, [0, 0, -2.115522529804794], [0, 0, -2.7501792887462324, 0, 0, 0]),
}


def energies(d):
    return [d.ui_x, d.uj_y, d.ui_y, d.uj_x, d.log_ratio, d.probability]


@pytest.mark.parametrize("permuted", [False, True])
def test_attempt_replays_four_energies_and_receivers(permuted):
    h = ladder()
    slots = [walker(w, permuted and w == 1) for w in range(3)]
    for i, draw, accepted, assignment, expected in TRIALS:
        d = h.attempt(slots[i], slots[i + 1], i, draw)
        assert (d.left, d.right, d.draw, d.accepted) == (i, i + 1, draw, accepted)
        close(energies(d), expected)
        for s in (i, i + 1):
            w = assignment[s]
            pair, bond, force, virial = RESULTS[s, w]
            m = slots[s].meta
            close([m["energy"], m["energy_pair"], m["energy_bond"]], [pair + bond, pair, bond])
            close(m["stress"], virial)
            a = slots[s]["atoms"]
            original = walker(w, permuted and s == 1)["atoms"]
            for key in ["tag", "x", "y", "z", "vx", "vy", "vz", "ix", "iy", "iz"]:
                np.testing.assert_array_equal(a[key], original[key])
            for axis, value in zip("xyz", force, strict=True):
                close(a["f" + axis], [value if tag == 73 else -value for tag in a["tag"]])
    assert h.exchange_attempts() == 0 and h.assignment == [0, 1, 2] and h.trace == []


def test_attempt_zero_coupling_keeps_bond_and_hard_endpoint():
    h = ladder([0.0, 1.0])
    x, y = walker(0), walker(2)
    d = h.attempt(x, y, 0, 0.0)
    assert d.accepted
    close(energies(d)[:4], [0.08, 0.025479441744238777, 0.02, 6.721598394997155])
    close([x.meta["energy_pair"], x.meta["energy_bond"]], [0, 0.02])
    close([x["atoms"]["f" + axis][0] for axis in "xyz"], [0.24, 0, 0.32])


@pytest.mark.parametrize("invalid", [{"mass": 2.0}, {"kind": 1}, {"endpoint": 0}])
def test_attempt_rejects_incompatible_atoms_without_writing(invalid):
    x, y = walker(0), walker(1, **invalid)
    with pytest.raises(ValueError, match=r"masses|bond"):
        ladder().attempt(x, y, 0, 0.0)
    np.testing.assert_array_equal(x["atoms"]["fx"], [99.0, 99.0])
    np.testing.assert_array_equal(y["atoms"]["fx"], [99.0, 99.0])


def test_attempt_requires_detached_matching_frames_and_valid_draw():
    h = ladder()
    x, y = walker(0), walker(1)
    for i, u in [(-1, 0.0), (2, 0.0), (0, -0.1), (0, 1.0), (0, np.nan)]:
        with pytest.raises(ValueError, match="edge and draw"):
            h.attempt(x, y, i, u)
    with pytest.raises(ValueError, match="distinct"):
        h.attempt(x, x, 0, 0.0)
    y.box = molpy.Box.cube(15.0)
    with pytest.raises(ValueError, match="box"):
        h.attempt(x, y, 0, 0.0)
    y = walker(1)
    y.meta["units_style"] = "metal"
    with pytest.raises(ValueError, match=r"unit|metal"):
        h.attempt(x, y, 0, 0.0)


@pytest.mark.parametrize("bad", [[0, 1, 0], [0, np.inf], [0, np.nan], [-0.1, 1], [0, 1.1]])
def test_constructor_requires_distinct_finite_couplings(bad):
    with pytest.raises(ValueError, match="lambda"):
        ladder(bad)


def test_run_requires_covering_list_and_bond_table_before_retry():
    h = atv.path.HRemd(LAM, 1.0, 0.002, 3, 11, 0.1, units="lj")
    f = walker(0)
    h.set_evaluator(atv.potentials.pair.LJSoft(1.0, 1.0, 3.0, p=2.0))
    with pytest.raises(ValueError, match="NeighborList"):
        h.run(f, 1)
    with pytest.raises(ValueError, match="NeighborList"):
        h.set_neighbor(atv.neighbor.NeighborList(2.9, 0.3))
    h.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    with pytest.raises(ValueError, match="bond type"):
        h.run(f, 1)
    h.set_evaluator(atv.potentials.bond.Harmonic([2.0], [1.1]))
    h.run(f, 1)
    assert h.exchange_attempts() == 1
    with pytest.raises(RuntimeError):
        h.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
    with pytest.raises(RuntimeError):
        h.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.1]))
    a = f["atoms"]
    a.insert("x", np.array([4.0, 5.0]))
    f["atoms"] = a
    with pytest.raises(ValueError, match="unchanged"):
        h.run(f, 1)


def test_set_evaluator_rejects_conflicting_coefficients():
    h = ladder()
    for pair in [atv.potentials.pair.LJSoft(1.0, 1.0, 3.0, lambda_=0.5), atv.potentials.pair.LJSoft(np.inf, 1.0, 3.0)]:
        with pytest.raises(ValueError, match=r"lambda|finite"):
            h.set_evaluator(pair)
    spring = atv.path.HRemd(73, 11, 1.0, [1.0, 2.0], 1.0, 0.002, 3, 11, 0.1, units="lj")
    with pytest.raises(RuntimeError):
        spring.set_evaluator(atv.potentials.pair.LJSoft(1.0, 1.0, 3.0))


def check_live_state(f, lam):
    # Differentiate the same closed form at the actual post-CSVR positions.
    a, m = f["atoms"], f.meta
    v = np.array([a["v" + k] for k in "xyz"])
    d = np.array([a[k][0] - a[k][1] for k in "xyz"])
    d -= 12 * np.rint(d / 12)
    r = np.linalg.norm(d)
    t, c = 1 / (r**6 + 0.5 * (1 - lam) ** 2), 3.0**-6
    pair = 4 * lam * (t * t - t - c * c + c)
    bond = 2 * (r - 1.1) ** 2
    force = (24 * lam * r**4 * t * (2 * t * t - t) - 4 * (r - 1.1) / r) * d
    for axis, value in zip("xyz", force, strict=True):
        close(a["f" + axis], [value, -value])
    close([m["energy"], m["energy_pair"], m["energy_bond"]], [pair + bond, pair, bond])
    close(m["stress"], np.outer(d, force)[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])
    ke = 0.5 * (v * v).sum()
    close([m["kinetic"], m["conserved"]], [ke, pair + bond + ke + m["thermostat_energy"]])


def test_run_continues_parity_permutation_and_baths():
    h, g = ladder(), ladder()
    x, y = walker(0), walker(0)
    h.run(x, 3)
    g.run(y, 1)
    first = g.trace
    g.attempt(g.replica(0), g.replica(1), 0, 0.0)
    g.run(y, 2)
    assert [d.left for d in h.trace] == [0, 1, 0]
    assert [d.left for d in g.trace] == [1, 0]
    order = [0, 1, 2]
    for d, e in zip(h.trace, first + g.trace, strict=True):
        assert (d.left, d.right, d.draw, d.accepted, energies(d)) == (e.left, e.right, e.draw, e.accepted, energies(e))
        if d.accepted:
            order[d.left], order[d.right] = order[d.right], order[d.left]
    assert h.assignment == g.assignment == order
    assert h.exchange_attempts() == g.exchange_attempts() == 3
    assert h.exchange_accepts() == g.exchange_accepts() == sum(d.accepted for d in h.trace) > 0
    for i, lam in enumerate(LAM):
        a, b = h.replica(i), g.replica(i)
        check_live_state(a, lam)
        for key in ["tag", "x", "y", "z", "ix", "iy", "iz", "vx", "vy", "vz", "fx", "fy", "fz"]:
            np.testing.assert_array_equal(a["atoms"][key], b["atoms"][key])
            if i == 0 and not key.startswith("v"):
                np.testing.assert_array_equal(x["atoms"][key], a["atoms"][key])
        for key in [
            "energy",
            "energy_pair",
            "energy_bond",
            "stress",
            "stress_kinetic",
            "kinetic",
            "thermostat_energy",
            "conserved",
        ]:
            np.testing.assert_array_equal(a.meta[key], b.meta[key])


def test_attempt_cancels_large_common_bonds_before_rounding():
    h = ladder()
    h.set_evaluator(atv.potentials.bond.Harmonic([1e22], [1.1]))
    d = h.attempt(walker(0), walker(1), 0, 0.001)
    close([d.log_ratio, d.probability], TRIALS[0][-1][-2:])
    assert d.accepted


def test_run_without_bonds_retains_unscaled_caller_velocities():
    h = atv.path.HRemd([0.0, 1.0], 1.0, 0.002, 1, 11, 0.1, units="lj")
    pair = atv.potentials.pair.LJSoft(1.0, 1.0, 3.0, p=2)
    h.set_evaluator(pair)
    pair.set_lambda(0.0)
    h.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))
    f = molpy.Frame()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(12.0)
    f["atoms"] = walker(1)["atoms"]
    h.run(f, 1)
    assert f.meta["energy"] == 0
    assert h.replica(1).meta["energy_pair"] < 0
    np.testing.assert_array_equal(f["atoms"]["vx"], [4.0, -4.0])


def test_replica_keeps_original_masses_after_owner_edit():
    h = ladder()
    frame = walker(0)
    h.run(frame, 1)
    atoms = frame["atoms"]
    atoms.insert("mass", np.array([7.0, 8.0]))
    frame["atoms"] = atoms
    np.testing.assert_array_equal(h.replica(1)["atoms"]["mass"], [1.0, 1.0])
