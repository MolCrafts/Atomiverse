"""Gibbs trials against the labeled-particle law and shifted 12–6 force."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_MC")


def _box(length, tags, points, *, optional=True):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(float(length))
    frame.meta["units_style"] = "lj"
    frame.meta["sample_id"] = length
    atoms = molpy.Block()
    tags = np.asarray(tags, dtype=np.int32)
    atoms.insert("tag", tags)
    atoms.insert("mass", tags.astype(float) + 0.5)
    if optional:
        atoms.insert("charge", -tags / 8)
    atoms.insert("type_id", (tags // 11).astype(np.uint32))
    atoms.insert("atomic_number", tags.astype(np.uint32))
    for i, axis in enumerate("xyz"):
        atoms.insert(axis, np.asarray(points, dtype=float).reshape(-1, 3)[:, i].copy())
        if optional:
            atoms.insert("v" + axis, tags / (i + 1))
            atoms.insert("i" + axis, tags + i)
    frame["atoms"] = atoms
    return frame


def _chain(seed, epsilon=1.0, **options):
    chain = atv.montecarlo.Gibbs(1.0, seed, units="lj", **options)
    for i in (0, 1):
        chain.set_neighbor(i, atv.neighbor.NeighborList(2.5, 0.3))
        chain.set_evaluator(i, atv.potentials.pair.LJCut(epsilon, 1.0, 2.5))
    return chain


def _snapshot(frame):
    return {k: np.array(frame["atoms"][k]).copy() for k in list(frame["atoms"].keys())}


def _same(frame, data):
    assert set(frame["atoms"].keys()) == set(data)
    for key, column in data.items():
        np.testing.assert_array_equal(frame["atoms"][key], column)


# Offline mt19937_64, uniform direction, victim, fractional site and acceptance
# draw. Panagiotopoulos (1987), doi:10.1080/00268978700101491. T*=1,
# Na=2, Nb=1. v=4(r^-12-r^-6), U=v(r)-v(2.5), F=-v'(r) r_vec/r.
@pytest.mark.parametrize(
    "seed,donor,victim,point,accepted",
    [
        (1, 0, 11, [3.6097192307563053, 0.16819382733381621, 2.8071849102633566], False),
        (2, 1, 22, [6.270563723217185, 7.402536800923263, 2.0232293133952477], True),
        (17, 1, 11, [5.613585861134295, 5.364865927040037, 3.171796185572201], False),
        (23, 0, 11, [5.013542154464939, 7.013379126083512, 2.549813896746835], True),
    ],
)
def test_run_shifted_pair(seed, donor, victim, point, accepted):
    chain = _chain(seed)
    start = [_box(12, [11, 22], [[2, 2, 2], [3.5, 2, 2]]), _box(8, [33], [(np.array(point) - [0.75, 1, 0]) % 8])]
    if donor:
        start.reverse()
    before = list(map(_snapshot, start))
    scored = chain.run(*start, 0)
    assert chain.last is None
    assert chain.attempts == 0
    assert scored[donor].meta["energy"] == pytest.approx(-0.30401970314257465, rel=1e-8)
    assert abs(scored[1 - donor].meta["energy"]) <= 1e-10
    snapshot = list(map(_snapshot, scored))
    result = chain.run(*scored, 1)
    move = chain.last
    assert chain.attempts == 1
    assert chain.accepts == int(accepted)
    assert (move["donor"], move["tag"], move["accepted"]) == (donor, victim, accepted)
    np.testing.assert_allclose(move["position"], point, rtol=1e-8, atol=0)
    assert move["delta_energy"] == pytest.approx(-0.45336149877742538, rel=1e-8)
    assert math.exp(move["log_ratio"]) == pytest.approx(0.4662497587049842, rel=1e-8)
    pair, single = (result[1 - donor], result[donor]) if accepted else (result[donor], result[1 - donor])
    assert abs(single.meta["energy"]) <= 1e-10
    assert pair.meta["energy"] == pytest.approx(-0.75738120192 if accepted else -0.30401970314257465, rel=1e-8)
    expected = np.array([-1.43660213600256, -1.91546951467008, 0] if accepted else [-1.1580288310461555, 0, 0])
    for frame, forces in [(pair, [-expected, expected]), (single, np.zeros((1, 3)))]:
        actual = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        np.testing.assert_allclose(actual, forces, rtol=1e-8, atol=1e-10)
    if accepted:
        assert list(single["atoms"]["tag"]) == [33 - victim]
        assert list(pair["atoms"]["tag"]) == [33, victim]
        np.testing.assert_allclose([pair["atoms"][k][1] for k in "xyz"], point, rtol=1e-8)
        assert sum(sum(f["atoms"]["mass"]) for f in result) == 67.5
        for frame in result:
            for row, tag in enumerate(frame["atoms"]["tag"]):
                old = snapshot[donor if tag != 33 else 1 - donor]
                src = list(old["tag"]).index(tag)
                for k in ("type_id", "atomic_number", "mass", "charge", "vx", "vy", "vz", "ix", "iy", "iz"):
                    assert frame["atoms"][k][row] == (0 if tag == victim and k.startswith("i") else old[k][src])
    else:
        for i, frame in enumerate(result):
            _same(frame, snapshot[i])
            for k in ("energy", "stress"):
                np.testing.assert_array_equal(frame.meta[k], scored[i].meta[k])
        chain.run(*result, 1)
        assert chain.attempts == 2 and chain.last["position"] != move["position"]
    for i, frame in enumerate(start):
        _same(frame, before[i])
        _same(scored[i], snapshot[i])
        assert result[i].meta["sample_id"] == frame.meta["sample_id"]


def test_run_split_replays_empty_and_net_zero_transfers():
    a = _box(8, [11], [[1, 2, 3]])
    b = _box(8, [], [])
    chain = _chain(1, 0.0)
    out = chain.run(a, b, 1)
    assert [len(f["atoms"]["tag"]) for f in out] == [0, 1]
    out = chain.run(*out, 1)
    assert [len(f["atoms"]["tag"]) for f in out] == [1, 0]
    assert chain.accepts == 2
    full = _chain(1, 0.0)
    batch = full.run(a, b, 2)
    for x, y in zip(out, batch, strict=True):
        _same(x, _snapshot(y))
    assert chain.last == full.last
    assert full.attempts == full.accepts == 2


def test_run_continues_after_transfer_without_optional_fields():
    # A single particle and equal volumes give acceptance probability one.
    pair = _box(8, [11], [[1, 2, 3]], optional=False), _box(8, [], [], optional=False)
    chain = _chain(1, 0.0)
    for expected in ([0, 1], [1, 0]):
        pair = chain.run(*pair, 1)
        assert [len(f["atoms"]["tag"]) for f in pair] == expected
        for f in pair:
            assert set(f["atoms"].keys()).isdisjoint({"vx", "vy", "vz", "charge", "ix", "iy", "iz"})
    assert chain.accepts == chain.attempts == 2


def test_run_refuses_lost_annotations_and_overlapping_tags():
    a = _box(8, [11], [[1, 2, 3]])
    b = a.copy()
    chain = _chain(1)
    with pytest.raises(ValueError, match="distinct"):
        chain.run(a, a, 1)
    with pytest.raises(ValueError, match="unique"):
        chain.run(a, b, 1)
    b["atoms"].insert("element", ["Na"])
    with pytest.raises(ValueError, match="element"):
        chain.run(a, b, 1)
    assert chain.attempts == 0


def test_run_rejects_incompatible_units_and_missing_empty_columns():
    a = _box(8, [11], [[1, 2, 3]])
    b = _box(8, [], [])
    chain = _chain(1)
    before = _snapshot(a)
    b.meta["units_style"] = "metal"
    with pytest.raises(ValueError, match="units"):
        chain.run(a, b, 1)
    b.meta["units_style"] = "lj"
    b["atoms"] = molpy.Block()
    with pytest.raises(ValueError, match=r"atoms\.x"):
        chain.run(a, b, 0)
    _same(a, before)
    assert chain.attempts == 0


def test_run_rebuilds_identity_columns_at_unchanged_populations():
    # Equal volumes and populations 2 -> 1 make both directions certain.
    # The first draw transfers 11 and the reverse draw transfers 33.
    a = _box(8, [11, 22], [[1, 1, 1], [3, 3, 3]])
    b = _box(8, [33], [[2, 2, 2]])
    chain = _chain(1, 0.0)
    left, right = chain.run(a, b, 2)
    assert chain.accepts == 2
    for frame, tags in [(left, [22, 33]), (right, [11])]:
        atoms = frame["atoms"]
        np.testing.assert_array_equal(atoms["tag"], tags)
        np.testing.assert_array_equal(atoms["atomic_number"], tags)
        np.testing.assert_array_equal(atoms["mass"], np.asarray(tags) + 0.5)
        np.testing.assert_array_equal(atoms["type_id"], np.asarray(tags) // 11)


# Panagiotopoulos (1987), doi:10.1080/00268978700101491, uniform dV.
# Offline mt19937_64(seed), dV=(2u-1)*width. Shifted 12-6 at T*=1 as above.
# For each pair scale d by (V'/V)^(1/3), W_ij=d_i F_j. J=(Va'/512)^2 (Vb'/1000)^3.
@pytest.mark.parametrize(
    "seed,width,dv,du,jacobian,log_ratio,accepted",
    [
        (3, 400, 47.012791698543225, 0.05855609793399541, 1.031726970038908, -0.02732202979361786, True),
        (1, 400, -292.8986847899738, 3.365721342163131, 0.39577059890543526, -4.2926418734407115, False),
        (2, 400, 322.88322095519544, 0.11929423280887952, 0.8254718569139231, -0.31109434118167245, False),
        (1, 2048, -1499.641266124666, None, None, None, False),
        (2, 2048, 1653.1620912906005, None, None, None, False),
    ],
)
def test_run_volume_shifted_pairs(seed, width, dv, du, jacobian, log_ratio, accepted):
    chain = _chain(seed, dv_max=width, volume_probability=1.0)
    a = _box(8, [11, 22], [[1, 1, 1], [1.75, 2, 1]])
    b = _box(10, [33, 44, 55], [[1, 1, 1], [1, 1.9, 2.2], [5, 5, 5]])
    scored = chain.run(a, b, 0)
    assert chain.last is None and chain.attempts == 0
    before = list(map(_snapshot, scored))
    out = chain.run(*scored, 1)
    trial = chain.last
    assert chain.attempts == 1 and chain.accepts == int(accepted)
    assert trial["accepted"] == accepted
    assert trial["donor"] is trial["tag"] is trial["position"] is None
    assert trial["delta_volume"] == pytest.approx(dv, rel=1e-8)
    if du is None:
        assert trial["delta_energy"] is trial["log_ratio"] is None
    else:
        assert trial["delta_energy"] == pytest.approx(du, rel=1e-8)
        assert trial["log_ratio"] == pytest.approx(log_ratio, rel=1e-8)
        assert math.exp(trial["log_ratio"] + trial["delta_energy"]) == pytest.approx(jacobian, rel=1e-8)

    if accepted:
        energies = [-0.6698716889974369, -0.3329731181311424]
        forces = [[1.378179995264744, 1.837573327019659, 0], [0, 0.760701460059889, 1.0142686134131853]]
        virials = [
            [-1.0643500054083592, -1.892177787392639, 0, -1.4191333405444793, 0, 0],
            [0, -0.6737298400116553, -1.1977419377984981, 0, 0, -0.8983064533488736],
        ]
    else:
        energies = [-0.75738120192, -0.30401970314257465]
        forces = [[1.4366021360025598, 1.91546951467008, 0], [0, 0.6948172986276934, 0.9264230648369244]]
        virials = [
            [-1.0774516020019198, -1.91546951467008, 0, -1.43660213600256, 0, 0],
            [0, -0.625335568764924, -1.1117076778043091, 0, 0, -0.833780758353232],
        ]
    for i, frame in enumerate(out):
        _same(scored[i], before[i])
        volume = (512, 1000)[i]
        target = volume + (dv if i == 0 else -dv) if accepted else volume
        assert frame.box.volume() == pytest.approx(target, rel=1e-8)
        assert frame.meta["energy"] == pytest.approx(energies[i], rel=1e-8)
        expected = np.zeros((2 + i, 3))
        expected[0] = forces[i]
        expected[1] = -expected[0]
        actual = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        for values, ref in [(actual, expected), (frame.meta["stress"], np.asarray(virials[i]))]:
            np.testing.assert_allclose(values, ref, rtol=1e-8, atol=0)
        if not accepted:
            _same(frame, before[i])
            assert frame.box.volume() == scored[i].box.volume()
            for key in ("energy", "stress"):
                np.testing.assert_array_equal(frame.meta[key], scored[i].meta[key])
        for key, column in before[i].items():
            if key in ("x", "y", "z"):
                np.testing.assert_allclose(
                    frame["atoms"][key], column * (target / volume) ** (1 / 3), rtol=1e-8, atol=0
                )
            elif key not in ("fx", "fy", "fz"):
                np.testing.assert_array_equal(frame["atoms"][key], column)


@pytest.mark.parametrize(
    "options",
    [
        {"dv_max": 1.0},
        {"volume_probability": 0.5},
        *({"dv_max": w, "volume_probability": 0.5} for w in (0, -1, math.inf, math.nan)),
        *({"dv_max": 1.0, "volume_probability": p} for p in (0, -1, 1.01, math.inf, math.nan)),
    ],
)
def test_constructor_requires_paired_finite_volume_options(options):
    with pytest.raises(ValueError, match=r"dv_max|volume_probability"):
        atv.montecarlo.Gibbs(1.0, 19, units="lj", **options)


@pytest.mark.parametrize("width", [1.0, 240.0])
def test_run_volume_batch_scores_periodic_images_after_rejections(width):
    # Each pair straddles a face. Its minimum-image distance is always
    # 1.25 times the cell scale. Shifted 12-6 and its derivative as above.
    a = _box(8, [11, 22], [[0.5, 1, 1], [7.25, 1, 1]])
    b = _box(10, [33, 44], [[1, 0.5, 1], [1, 9.25, 1]])
    chain = _chain(19, dv_max=width, volume_probability=1.0)
    result = chain.run(a, b, 64)
    if width == 240.0:
        assert 0 < chain.accepts < chain.attempts
    for frame, initial, axis in zip(result, (512, 1000), "xy", strict=True):
        r = 1.25 * (frame.box.volume() / initial) ** (1 / 3)
        assert r < 2.5
        energy = 4 * (r**-12 - r**-6 - 2.5**-12 + 2.5**-6)
        force = 24 * (2 * r**-13 - r**-7)
        assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
        np.testing.assert_allclose(frame["atoms"]["f" + axis], [force, -force], rtol=1e-8, atol=0)


def test_run_mixed_uses_current_counts_and_volumes_and_replays_split_calls():
    start = _box(8, [11, 22], [[1, 1, 1], [2, 2, 2]]), _box(8, [33, 44], [[2, 2, 2], [4, 4, 4]])
    options = {"dv_max": 64.0, "volume_probability": 0.5}
    split = _chain(19, 0, **options)
    pair = start
    accepted = []
    for _ in range(80):
        counts = [len(f["atoms"]["tag"]) for f in pair]
        volumes = [f.box.volume() for f in pair]
        pair = split.run(*pair, 1)
        trial = split.last
        donor, dv = trial["donor"], trial["delta_volume"]
        if dv is not None:
            assert donor is trial["tag"] is trial["position"] is None
            ratio = counts[0] * math.log1p(dv / volumes[0]) + counts[1] * math.log1p(-dv / volumes[1])
            if trial["accepted"]:
                volumes[0] += dv
                volumes[1] -= dv
                accepted.append("V")
        elif counts[donor]:
            recipient = 1 - donor
            ratio = math.log(counts[donor] * volumes[recipient] / ((counts[recipient] + 1) * volumes[donor]))
            if trial["accepted"]:
                counts[donor] -= 1
                counts[recipient] += 1
                accepted.append("T")
        else:
            assert not trial["accepted"] and trial["log_ratio"] is trial["delta_energy"] is None
            continue
        assert trial["log_ratio"] == pytest.approx(ratio, abs=1e-12)
        assert trial["delta_energy"] == 0
        assert [len(f["atoms"]["tag"]) for f in pair] == counts
        np.testing.assert_allclose([f.box.volume() for f in pair], volumes, rtol=1e-12)
    assert "TVT" in "".join(accepted)
    full = _chain(19, 0, **options)
    batch = full.run(*start, 80)
    assert full.accepts == split.accepts == len(accepted)
    assert full.last == split.last
    for x, y in zip(pair, batch, strict=True):
        assert x.box.volume() == y.box.volume()
        _same(x, _snapshot(y))
