"""Public NEB evaluator sums and the last evaluated band."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

import atomiverse as atv


def image(x, y=0.0, *, pair=False, bond=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    n = 2 if pair else 1
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    if pair:
        atoms.insert("type_id", np.ones(n, dtype=np.uint32))
    atoms.insert("x", np.array([5.0, 7.0 + x] if pair else [x]))
    atoms.insert("y", np.full(n, 5.0 if pair else y))
    atoms.insert("z", np.full(n, 5.0 if pair else 0.0))
    frame["atoms"] = atoms
    if bond:
        bonds = molpy.Block()
        for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
            bonds.insert(key, np.array([value], dtype=np.uint32))
        frame["bonds"] = bonds
    return frame


def quartic(frame):
    a = frame["atoms"]
    x = a["x"][-1] - (7 if len(a["x"]) == 2 else 0)
    frame.meta["energy"] = float((x * x - 1) ** 2)
    a["fx"] = np.zeros_like(a["x"])
    a["fx"][-1] = 4 * x * (1 - x * x)
    a["fy"] = np.zeros_like(a["x"])
    a["fz"] = np.zeros_like(a["x"])


def transverse(frame):
    a = frame["atoms"]
    y = a["y"][-1] - (4.75 if len(a["y"]) == 2 else 0)
    frame.meta["energy"] = float(y * y)
    a["fx"] = np.zeros_like(a["x"])
    a["fy"] = np.zeros_like(a["x"])
    a["fy"][-1] = -2 * y
    a["fz"] = np.zeros_like(a["x"])


def lj():
    return atv.potentials.pair.LJCut(1.0, 1.0, 2.5, energy_shift=False)


def check(actual, expected):
    expected = np.asarray(expected)
    tolerance = np.where(expected == 0, 1e-12, 1e-8 * np.abs(expected))
    assert np.all(np.abs(np.asarray(actual) - expected) <= tolerance), (actual, expected)


# Exact rational evaluation for x = r - 2 and y = 1/4 in metal units.
# Henkelman & Jónsson, JCP 113, 9978 (2000), Eqs. 8–12, and Henkelman,
# Uberuaga & Jónsson, JCP 113, 9901 (2000), Eqs. 2–5. Tangent +x on b.
# LJ: u = r^-6 below 2.5, E = 4u(u-1), F_b = 24u(2u-1)/r.
# Bond: (r-1)^2/8. Callback: (x²-1)²+y². No shifts, tails or exclusions.
@pytest.mark.parametrize(
    "mode,peak,climbing_fx",
    [
        ("callback", 2, -0.4921875),
        ("lj", 3, 0.0),
        ("callback+lj", 2, -0.37219295369337746),
        ("bond+lj", 3, 0.4375),
        ("callback+bond+lj", 2, -0.09094295369337745),
        ("lj+bond+callback", 2, -0.09094295369337745),
    ],
)
def test_prescribed_image_forces_and_physical_shares(mode, peak, climbing_fx):
    pair, bond, callback = "lj" in mode, "bond" in mode, "callback" in mode
    frames = [image(x, 0.25, pair=pair, bond=bond) for x in (-1.0, -0.5, 0.125, 0.75, 1.0)]
    for key in ("energy", "energy_pair", "energy_bond", "energy_angle"):
        frames[0].meta[key] = 17.0
    band = atv.path.NEB(frames[-1], frames[1:-1], 2.0, climb_after=0)
    for term in mode.split("+"):
        if term == "callback":
            band.set_evaluator(quartic)
            band.set_evaluator(transverse)
        elif term == "bond":
            band.set_evaluator(atv.potentials.bond.Harmonic([0.125], [1.0]))
        else:
            band.set_evaluator(lj())
            band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
    assert band.run(frames[0], 1) == 1
    assert not band.converged and band.climbing_image == peak
    ep = np.array([0, -0.3203365942785747, -0.04296986288034042, 0, 0]) * pair
    eb = np.array([0, 0.03125, 0.158203125, 0.3828125, 0.5]) * bond
    ec = np.array([0.0625, 0.625, 1.031494140625, 0.25390625, 0.0625]) * callback
    reaction = (
        [0, 1.2830288310461557, 0.40124454630662254, 0.4375, 0]
        if bond
        else [0, 1.1580288310461557, 0.11999454630662255, 0, 0]
    )
    fx = [0, 0.25, 0, -0.75, 0]
    fx[peak] = climbing_fx
    for i, (f, source) in enumerate(zip(band.images, frames, strict=True)):
        check(
            [f.meta[k] for k in ("energy", "energy_pair", "energy_bond", "energy_angle")],
            [ep[i] + eb[i] + ec[i], ep[i], eb[i], 0],
        )
        expected = [[reaction[i], 0, 0]] if pair else []
        expected.append([fx[i], -0.5 if callback and 0 < i < 4 else 0, 0])
        check(np.column_stack([f["atoms"][k] for k in ("fx", "fy", "fz")]), expected)
        for key in ("tag", "x", "y", "z"):
            np.testing.assert_array_equal(f["atoms"][key], source["atoms"][key])
        assert "fx" not in source["atoms"]
    assert frames[0].meta["energy"] == 17.0


@pytest.mark.parametrize("cutoff", [None, 2.0])
def test_pair_requires_covering_list(cutoff):
    band = atv.path.NEB(image(1.0, pair=True), 3, 2.0)
    band.set_evaluator(lj())
    if cutoff is not None:
        band.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.1))
    with pytest.raises((ValueError, RuntimeError), match=r"neighbor|Neighbor|cutoff"):
        band.run(image(-1.0, pair=True), 1)


def test_only_bond_terms_require_topology():
    end = image(1.0)
    end["bonds"] = molpy.Block()
    band = atv.path.NEB(end, 3, 2.0)
    band.set_evaluator(quartic)
    band.run(image(-1.0), 1)
    assert band.images[1].meta["energy"] == 1.0
    band.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    with pytest.raises(ValueError, match="bonds"):
        band.run(image(-1.0), 1)


def test_neighbor_wrap_preserves_continuous_coordinates():
    frames = [image(x, pair=True) for x in (-1.0, -0.5, 0.0)]
    for f in frames:
        f["atoms"]["x"] += 20.0
    seen = []

    def observe(f, positions=seen):
        positions.append(f["atoms"]["x"].copy())
        f.meta["energy"] = 0.0
        for key in ("fx", "fy", "fz"):
            f["atoms"][key] = np.zeros(2)

    band = atv.path.NEB(frames[2], [frames[1]], 2.0)
    wrapped = []

    band.set_evaluator(observe, continuous=True)
    band.set_evaluator(lambda f: observe(f, wrapped))
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
    band.set_evaluator(lj())
    band.run(frames[0], 1)
    for f, output, position in zip(frames, band.images, seen, strict=True):
        np.testing.assert_array_equal(output["atoms"]["x"], f["atoms"]["x"])
        np.testing.assert_array_equal(position, f["atoms"]["x"])
    np.testing.assert_array_equal(wrapped, np.array(seen) - 20.0)
    check(band.images[1].meta["energy"], -0.3203365942785747)
    for f in frames:
        f["atoms"].insert("fixed", np.array([1, 0], dtype=np.int32))
    locked = atv.path.NEB(frames[2], 3, 2.0)
    locked.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
    locked.set_evaluator(lj())
    with pytest.raises(ValueError, match="wrapping"):
        locked.run(frames[0], 1)


@pytest.mark.parametrize("key", ["tag", "type_id", "atomic_number"])
def test_callback_cannot_change_identity(key):
    def changed(f):
        quartic(f)
        if key == "tag":
            f["atoms"][key][0] += 1
        else:
            f["atoms"].insert(key, np.ones(1, dtype=np.uint32))

    band = atv.path.NEB(image(1.0), 3, 2.0)
    band.set_evaluator(changed)
    with pytest.raises(ValueError, match="identities"):
        band.run(image(-1.0), 1)


def test_callback_failure_preserves_result_and_releases_native_session():
    start = image(-1.0, pair=True)
    band = atv.path.NEB(image(1.0, pair=True), 3, 2.0)
    band.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
    band.set_evaluator(lj())
    fail = False

    def term(f):
        if fail:
            raise LookupError("lost surface")
        with pytest.raises(RuntimeError, match="running"):
            band.set_evaluator(quartic)
        with pytest.raises(RuntimeError, match="running"):
            band.run(start, 1)
        quartic(f)

    band.set_evaluator(term)
    band.run(start, 1)
    saved = band.images
    fail = True
    with pytest.raises(LookupError, match="lost surface"):
        band.run(start, 2)
    assert band.images is saved and band.iterations == 1
    fail = False
    assert band.run(start, 1) == 1
    check(band.images[1].meta["energy"], 1 - 63 / 1024)


@pytest.mark.parametrize("continuous", [False, True])
def test_climb_finds_quartic_saddle_from_even_band(continuous):
    # V=(x²-1)²+y². The Hessian at zero is diag(-4,2), the minima are at ±1.
    start, end = image(-1.0), image(1.0)
    band = atv.path.NEB(end, 6, 2.0, climb_after=5, ftol=1e-13)
    band.set_evaluator(quartic, continuous=continuous)
    band.set_evaluator(transverse, continuous=continuous)
    assert 5 < band.run(start, 500) <= 500
    c = band.climbing_image
    assert band.converged and 0 < c < 5
    assert abs(band.images[c]["atoms"]["x"][0]) <= 1e-8
    assert abs(band.images[c].meta["energy"] - band.images[0].meta["energy"] - 1) <= 1e-8
    for i, f in enumerate(band.images):
        # At zero projected force the springs space each side uniformly.
        x = (i - c) / (c if i <= c else 5 - c)
        check([f["atoms"][key][0] for key in "xyz"], [x, 0, 0])
        check(f.meta["energy"], (x * x - 1) ** 2)
        check([f["atoms"][key][0] for key in ("fx", "fy", "fz")], [0, 0, 0])
    for initial, result in ((start, band.images[0]), (end, band.images[-1])):
        np.testing.assert_array_equal(result["atoms"]["x"], initial["atoms"]["x"])


@pytest.mark.parametrize("continuous", [False, True])
def test_each_callback_adds_its_own_virial_on_a_fresh_frame(continuous):
    start = image(-1.0, pair=True)
    start.meta["stress"] = [99.0] * 6
    band = atv.path.NEB(image(1.0, pair=True), 3, 2.0, climb_after=0)

    def term(f):
        assert "stress" not in f.meta
        quartic(f)
        f.meta["stress"] = [0.0, float(f["atoms"]["x"][1]), 0.0, 0.0, 0.0, 0.0]

    band.set_evaluator(term)
    band.set_evaluator(lj())
    band.set_evaluator(term, continuous=continuous)
    band.set_neighbor(atv.neighbor.NeighborList(2.5))
    band.run(start, 1)
    # Native xx = r F_b, for r = 1, 2, 3. Both callbacks supply yy.
    for f, xx, yy in zip(band.images, (24, -0.36328125, 0), (12, 14, 16), strict=True):
        check(f.meta["stress"], [xx, yy, 0, 0, 0, 0])
    check(band.images[1].meta["energy"], 2 - 63 / 1024)
    check(start.meta["stress"], [99] * 6)


@pytest.mark.parametrize("omitted", ["energy", "fz"])
def test_callback_cannot_reuse_an_earlier_images_output(omitted):
    start = image(-1.0)
    quartic(start)
    band = atv.path.NEB(image(1.0), 3, 2.0)

    def term(f):
        middle = f["atoms"]["x"][0] == 0
        if not middle or omitted != "energy":
            f.meta["energy"] = 0.0
        for key in ("fx", "fy", "fz"):
            if not middle or omitted != key:
                f["atoms"][key] = np.zeros(1)

    band.set_evaluator(term)
    with pytest.raises(ValueError, match="finite energy" if omitted == "energy" else "finite forces"):
        band.run(start, 1)
