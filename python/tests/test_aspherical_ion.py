import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_POTENTIALS")

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

BOHR = 1 / 1.8897261245650618
HARTREE = 27.211386245988
CUTOFF = 4 * BOHR


def _term(ion=0, **settings):
    pair = atv.potentials.pair
    shape = pair.DipolarShape(0.5287, 1.5723, 1.6838)
    oo = pair.IonRadial(970.7, 2.674, 68.2, 783, 1, 1)
    sio = pair.IonRadial(2930.9, 3.906, 2, 25, 2.2, 2.2)
    ligand = pair.IonLigand(37.15, 1.499, 47863, 9.921, sio)
    return pair.AsphericalIon(CUTOFF, ion, shape, oo, {1 - ion: ligand}, **settings)


def _frame(xyz, types, side=24):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(side * BOHR)
    atoms = molpy.Block()
    for key, values in zip("xyz", np.asarray(xyz).T, strict=True):
        atoms.insert(key, (values + side / 2) * BOHR)
    atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


N, P, Q = np.array([[2, 2, 1], [1, -2, 2], [2, -1, -2]]) / 3


def _cage(plus, minus, ion=0, *, ring_radius=3.2, cosine=0):
    sine = np.sqrt(1 - cosine**2)
    ring = [ring_radius * (cosine * N + sine * u) for u in (P, -P, Q, -Q)]
    return _frame([[0, 0, 0], plus * N, -minus * N, *ring], [ion] + [1 - ion] * 6)


def _evaluate(frame, term):
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(CUTOFF, 0.3))
    driver.set_evaluator(term)
    driver.run(frame)


def test_constructor_settings_are_read_only():
    term = _term(ion=1, tol=1e-11, max_iter=27)
    assert term.eta is None
    assert term.cutoff == CUTOFF
    assert term.ion_type == 1
    assert term.shape.D == 0.5287
    assert term.radial.C6 == 68.2
    assert term.tol == 1e-11
    assert term.max_iter == 27
    rows = term.ligands
    assert rows[0].radial.C8 == 25
    with pytest.raises(AttributeError):
        rows[0].A = 0
    rows.clear()
    assert term.ligands[0].A == 37.15
    for key in ("cutoff", "ion_type", "shape", "radial", "ligands", "tol", "max_iter"):
        with pytest.raises(AttributeError):
            setattr(term, key, getattr(term, key))


@needs_neighbor
@pytest.mark.parametrize("model", ["GbObc1", "GbObc2"])
def test_evaluate_shapes_follow_input_tags_with_obc(model):
    # The ligand is in a lower spatial bin. Repulsion contracts the ion and
    # pushes its dipolar extension away from the ligand along positive x.
    frame = _frame([[1.6, 0, 0], [-1.6, 0, 0]], [0, 1])
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([91, 12], dtype=np.int32))
    atoms.insert("charge", np.array([-1.0, 1.0]))
    frame["atoms"] = atoms
    term = _term()
    gb = getattr(atv.potentials, model)
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(CUTOFF, 0.3))
    driver.set_evaluator(term)
    driver.set_evaluator(gb([1.5, 1.6], [0.8, 0.9], gb.Mode.CutoffPeriodic, CUTOFF))
    driver.run(frame)
    np.testing.assert_array_equal(frame["atoms"]["tag"], [91, 12])
    assert term.radius_changes[0] < 0
    assert term.shape_vectors[0, 0] > 0
    assert term.radius_changes[1] == 0
    np.testing.assert_array_equal(term.shape_vectors[1], [0, 0, 0])


# Serva et al., doi:10.1063/5.0029702, Eqs. 6–10, Tables I and III.
# O at the centre, six Si along the axes in _cage (distances in bohr).
# Independent Decimal (54 digits) nested bisection of dE/ds = dE/dv = 0
# for nu = v*n. Central differences in r and cos(theta) at fixed shape
# (step 1e-16) check the radial and transverse forces. The distorted load
# S+ + S- - 2*S0 = 0.01466505180711746 Ha/bohr would drive a quadrupole.
@pytest.mark.parametrize("ion", [0, 1])
@pytest.mark.parametrize(
    "plus, minus, radius, shape, energy, forces, virial",
    [
        (
            3.2,
            3.2,
            -0.4737330445858746,
            [0, 0, 0],
            2.324796310245108,
            [
                [0, 0, 0],
                [0.17764038257855294, 0.17764038257855294, 0.08882019128927647],
                [-0.17764038257855294, -0.17764038257855294, -0.08882019128927647],
                [0.08882019128927647, -0.17764038257855294, 0.17764038257855294],
                [-0.08882019128927647, 0.17764038257855294, -0.17764038257855294],
                [0.17764038257855294, -0.08882019128927647, -0.17764038257855294],
                [-0.17764038257855294, 0.08882019128927647, 0.17764038257855294],
            ],
            [1.7053476727541081, 1.7053476727541081, 1.7053476727541081, 0, 0, 0],
        ),
        (
            2.9,
            3.6,
            -0.47644552900359194,
            [-0.023901805430197747, -0.023901805430197747, -0.011950902715098874],
            2.3538186069217315,
            [
                [-0.227260152370616, -0.227260152370616, -0.113630076185308],
                [0.31257884166143945, 0.31257884166143945, 0.15628942083071973],
                [-0.0920439298183516, -0.0920439298183516, -0.0460219649091758],
                [0.09019579964961014, -0.17534766890357417, 0.17786963410139722],
                [-0.08683317938584606, 0.17871028916733822, -0.17618832396951517],
                [0.17871028916733822, -0.08683317938584606, -0.17618832396951517],
                [-0.17534766890357417, 0.09019579964961014, 0.17786963410139722],
            ],
            [
                1.7693790802985931,
                1.7693790802985931,
                1.716953419129933,
                0.06990088155821374,
                0.03495044077910687,
                0.03495044077910687,
            ],
        ),
    ],
)
@needs_neighbor
def test_evaluate_stationary_cage(ion, plus, minus, radius, shape, energy, forces, virial):
    frame = _cage(plus, minus, ion)
    term = _term(ion)
    _evaluate(frame, term)
    np.testing.assert_array_equal(term.shape_tensors, np.zeros((7, 6)))
    assert frame.meta["energy_pair"] == frame.meta["energy"]
    assert frame.meta["energy"] / HARTREE == pytest.approx(energy, rel=1e-8, abs=0)
    np.testing.assert_allclose(term.radius_changes, [radius] + [0] * 6, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(term.shape_vectors, [shape] + [[0] * 3] * 6, rtol=1e-8, atol=1e-12)
    force = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(force * BOHR / HARTREE, forces, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.asarray(frame.meta["stress"]) / HARTREE, virial, rtol=1e-8, atol=1e-12)


def _aim(**settings):
    pair = atv.potentials.pair
    radial = pair.IonRadial(0, 1, 0, 0, 1, 1)
    ligand = pair.IonLigand(1, 1, 1, 2, radial)
    return pair.AsphericalIon(CUTOFF, 0, pair.DipolarShape(1, 1, 1), radial, {1: ligand}, eta=2, **settings)


def test_constructor_quadrupolar_properties_are_read_only():
    term = _aim()
    assert term.eta == 2
    assert term.shape_tensors.shape == (0, 6)
    with pytest.raises(AttributeError):
        term.eta = 1
    with pytest.raises(AttributeError):
        term.shape_tensors = np.zeros((1, 6))


# Jahn & Madden, doi:10.1016/j.pepi.2007.04.002, Eqs. (5)–(6), with the
# illustrative atomic-unit coefficients in _aim. Fourfold symmetry fixes
# nu = v N and kappa = q (N N^T - I/3). For c = N.u and y = exp(s + c v
# + (3 c² - 1) q - r), each ligand contributes y + y² and S = y + 2 y².
# Python 3.12.3 Decimal (72 digits), subtract the following residuals divided
# by (4, 4, 10) from (s, v, q), starting at zero until max |g| < 1e-49:
# 2 sinh(s) + sum S, 2 v exp(v²) + sum c S, 16 q exp(8 q²/3)/3 + sum (3 c² - 1) S.
# F from centred Cartesian differences at fixed shape with h = 1e-21 bohr,
# oxygen by momentum balance, virial from sum R x F (outer product).
@pytest.mark.parametrize(
    "plus, minus, cosine, radius, v, q, energy, forces, virial",
    [
        (
            3,
            3,
            0,
            -0.14054297910745703,
            0,
            0,
            2.290568882605815,
            [
                [0, 0, 0],
                [0.031334691435812155, 0.031334691435812155, 0.015667345717906078],
                [-0.031334691435812155, -0.031334691435812155, -0.015667345717906078],
                [0.015667345717906078, -0.031334691435812155, 0.031334691435812155],
                [-0.015667345717906078, 0.031334691435812155, -0.031334691435812155],
                [0.031334691435812155, -0.015667345717906078, -0.031334691435812155],
                [-0.031334691435812155, 0.015667345717906078, 0.031334691435812155],
            ],
            [0.28201222292230943, 0.28201222292230943, 0.28201222292230943, 0, 0, 0],
        ),
        (
            2.5,
            3.5,
            0,
            -0.1462833425084249,
            -0.024998024771184325,
            -0.0044918362102032115,
            2.3028591914404024,
            [
                [-0.0343945349930759, -0.0343945349930759, -0.01719726749653795],
                [0.051961209622157535, 0.051961209622157535, 0.025980604811078768],
                [-0.018609675022392705, -0.018609675022392705, -0.009304837511196352],
                [0.015906992194323576, -0.031031734093663853, 0.0314228592411555],
                [-0.015385491997668043, 0.031553234290319386, -0.031162109142827736],
                [0.031553234290319386, -0.015385491997668043, -0.031162109142827736],
                [-0.031031734093663853, 0.015906992194323576, 0.0314228592411555],
            ],
            [
                0.28648701204913696,
                0.28648701204913696,
                0.28284602130822767,
                0.0048546543212124,
                0.0024273271606062,
                0.0024273271606062,
            ],
        ),
        (
            2.5,
            3.5,
            0.6,
            -0.13748757477016552,
            -0.07406994213628317,
            -0.03877159726119517,
            2.2929775812922735,
            [
                [-0.10474844499079324, -0.10474844499079324, -0.05237422249539662],
                [0.0460234586022316, 0.0460234586022316, 0.0230117293011158],
                [-0.01840190468844909, -0.01840190468844909, -0.009200952344224545],
                [0.030718183534498674, -0.003591198761239304, 0.032513782915118326],
                [0.007845262004006688, 0.042154644299744665, -0.013232060145865645],
                [0.042154644299744665, 0.007845262004006688, -0.013232060145865645],
                [-0.003591198761239304, 0.030718183534498674, 0.032513782915118326],
            ],
            [
                0.3036874973578147,
                0.3036874973578147,
                0.1994356506041104,
                0.13900246233827238,
                0.06950123116913619,
                0.06950123116913619,
            ],
        ),
    ],
    ids=["cubic", "axial", "tilted"],
)
@needs_neighbor
def test_evaluate_quadrupolar_cage(plus, minus, cosine, radius, v, q, energy, forces, virial):
    frame = _cage(plus, minus, ring_radius=3, cosine=cosine)
    term = _aim()
    _evaluate(frame, term)
    tensor = q * (np.outer(N, N) - np.eye(3) / 3)
    packed = tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    force = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    for actual, expected in (
        (np.array([frame.meta["energy"], frame.meta["energy_pair"]]) / HARTREE, [energy, energy]),
        (term.radius_changes, [radius] + [0] * 6),
        (term.shape_vectors, [v * N] + [[0] * 3] * 6),
        (term.shape_tensors, [packed] + [[0] * 6] * 6),
        (force * BOHR / HARTREE, forces),
        (np.asarray(frame.meta["stress"]) / HARTREE, virial),
    ):
        reference = np.asarray(expected)
        nonzero = reference != 0
        np.testing.assert_allclose(actual[nonzero], reference[nonzero], rtol=1e-8, atol=0)
        np.testing.assert_allclose(actual[~nonzero], 0, rtol=0, atol=1e-12)
    copy = term.shape_tensors
    copy.fill(1)
    np.testing.assert_array_equal(term.shape_tensors[1:], np.zeros((6, 6)))


@needs_neighbor
def test_evaluate_radial_oxygen_pair_across_boundary():
    # Same tables, two O separated by 3.5 bohr. 4D + V(r) and -V'(r)
    # from a 64-digit Decimal central difference with step 1e-20 bohr.
    frame = _frame([[10, 0, 0], [-10.5, 0, 0]], [0, 0])
    term = _term()
    _evaluate(frame, term)
    assert frame.meta["energy"] / HARTREE == pytest.approx(2.195695467185321, rel=1e-8)
    assert frame["atoms"]["fx"][1] * BOHR / HARTREE == pytest.approx(0.22221919064008595, rel=1e-8)
    np.testing.assert_array_equal(term.radius_changes, [0, 0])


@pytest.mark.parametrize("model", [_term, _aim])
@pytest.mark.parametrize("short", [False, True])
@needs_neighbor
def test_evaluate_requires_covering_list(short, model):
    driver = atv.Evaluate(units="metal")
    if short:
        driver.set_neighbor(atv.neighbor.NeighborList(CUTOFF / 2, 0.1))
    driver.set_evaluator(model())
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.run(_cage(2.9, 3.6))


@pytest.mark.parametrize("model", [_term, _aim])
@needs_neighbor
def test_evaluate_nonconvergence_preserves_results(model):
    term = model(max_iter=1)
    _evaluate(_frame([[0, 0, 0], [5, 0, 0]], [0, 1]), term)
    failed = _cage(2.5, 3.5, ring_radius=3, cosine=0.6) if model is _aim else _cage(2.9, 3.6)
    with pytest.raises(RuntimeError, match="did not converge"):
        _evaluate(failed, term)
    assert "energy" not in failed.meta
    assert "energy_pair" not in failed.meta
    assert "stress" not in failed.meta
    for axis in "xyz":
        assert "f" + axis not in failed["atoms"]
    np.testing.assert_array_equal(term.shape_tensors, np.zeros((2, 6)))
    np.testing.assert_array_equal(term.radius_changes, [0, 0])
    np.testing.assert_array_equal(term.shape_vectors, np.zeros((2, 3)))


@pytest.mark.parametrize("types", [[0, 0], [0, 1], [1, 1]])
@needs_neighbor
def test_evaluate_rejects_overlap(types):
    with pytest.raises(RuntimeError, match="overlap"):
        _evaluate(_frame([[0, 0, 0], [0, 0, 0]], types), _term())


@needs_neighbor
def test_evaluate_rejects_unknown_type():
    with pytest.raises(ValueError, match="ligand row"):
        _evaluate(_frame([[0, 0, 0], [3, 0, 0]], [0, 2]), _term())
