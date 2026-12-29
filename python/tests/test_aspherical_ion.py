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


def _cage(plus, minus, ion=0):
    n, p, q = np.array([[2, 2, 1], [1, -2, 2], [2, -1, -2]]) / 3
    return _frame([[0, 0, 0], plus * n, -minus * n, 3.2 * p, -3.2 * p, 3.2 * q, -3.2 * q], [ion] + [1 - ion] * 6)


def _evaluate(frame, term):
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(CUTOFF, 0.3))
    driver.set_evaluator(term)
    driver.run(frame)


def test_constructor_settings_are_read_only():
    term = _term(ion=1, tol=1e-11, max_iter=27)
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
    assert frame.meta["energy_pair"] == frame.meta["energy"]
    assert frame.meta["energy"] / HARTREE == pytest.approx(energy, rel=1e-8, abs=0)
    np.testing.assert_allclose(term.radius_changes, [radius] + [0] * 6, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(term.shape_vectors, [shape] + [[0] * 3] * 6, rtol=1e-8, atol=1e-12)
    force = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(force * BOHR / HARTREE, forces, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.asarray(frame.meta["stress"]) / HARTREE, virial, rtol=1e-8, atol=1e-12)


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


@pytest.mark.parametrize("short", [False, True])
@needs_neighbor
def test_evaluate_requires_covering_list(short):
    driver = atv.Evaluate(units="metal")
    if short:
        driver.set_neighbor(atv.neighbor.NeighborList(CUTOFF / 2, 0.1))
    driver.set_evaluator(_term())
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.run(_cage(2.9, 3.6))


@needs_neighbor
def test_evaluate_nonconvergence_preserves_results():
    term = _term(max_iter=1)
    _evaluate(_frame([[0, 0, 0], [5, 0, 0]], [0, 1]), term)
    with pytest.raises(RuntimeError, match="did not converge"):
        _evaluate(_cage(2.9, 3.6), term)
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
