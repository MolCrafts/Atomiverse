"""Salt-dependent OBC polar terms, ACE and indirect forces through Evaluate."""

import math
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from gb_obc_helpers import _frame

_MODELS = [atv.potentials.GbObc1, atv.potentials.GbObc2]


@pytest.mark.parametrize("cls", _MODELS)
def test_constructor_validates_read_only_kappa(cls):
    assert cls([1.5], [0.8]).kappa == 0.0
    for value in (-1, math.inf, math.nan):
        with pytest.raises(ValueError, match="kappa"):
            cls([1.5], [0.8], kappa=value)
    gb = cls([1.5], [0.8], kappa=0.2)
    assert gb.kappa == 0.2
    with pytest.raises(AttributeError):
        gb.kappa = 1.0


@pytest.mark.parametrize("cls", _MODELS)
def test_single_point_directs_to_listed_evaluation(cls):
    with pytest.raises(RuntimeError, match=r"Evaluate\.set_neighbor"):
        atv.single_point(_frame(), cls([1.5], [0.8]))


@pytest.mark.parametrize("cls", _MODELS)
@pytest.mark.parametrize("kappa", [0.0, 0.125])
def test_run_requires_a_registered_list(cls, kappa):
    gb = cls([1.5], [0.8], kappa=kappa)
    with pytest.raises(RuntimeError, match="neighbor"):
        atv.Evaluate(units="real").set_evaluator(gb).run(_frame())


if hasattr(_cpp._Evaluate, "set_neighbor"):
    # OpenMM 8.6.1.dev-b399af4 Reference GBSAOBC1Force and GBSAOBC2Force.
    # Each model used the parameters below in nm, 12 Da particles and both Coulomb
    # coefficients matched to 138.93545764498222 kJ nm/mol/e². Axes in order:
    # model, NoCutoff/CutoffPeriodic (0.8 nm), kappa (0/1.25 nm⁻¹), SA (ACE/None),
    # getState potential energy (kcal/mol) then xyz forces per atom (kcal/mol/Å).
    _PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/gb_obc_salt.npy")

    @pytest.mark.parametrize("model", range(2))
    @pytest.mark.parametrize("periodic", [0, 1])
    @pytest.mark.parametrize("polar_only", [0, 1])
    def test_run_matches_salt_and_neutral_chain_forces(model, periodic, polar_only):
        cls = _MODELS[model]
        xyz = np.array([[1.2, 2.1, 3.4], [3.9, 3.7, 4.5], [-0.8, 3.2, 5.2], [9.6, 4.7, 6.5]])
        if periodic:
            xyz %= 30
        else:
            xyz[:, 0] += 10
        tags = np.array([42, 7, 31, 11], dtype=np.int32)
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(30)
        frame.meta["units_style"] = "real"
        atoms = molpy.Block()
        atoms.insert("tag", tags.copy())
        atoms.insert("type_id", np.arange(4, dtype=np.uint64))
        atoms.insert("charge", np.array([0.37, -0.52, 0.15, 0.0]))
        for axis, values in zip("xyz", xyz.T, strict=True):
            atoms.insert(axis, values.copy())
        frame["atoms"] = atoms
        mode = cls.Mode.CutoffPeriodic if periodic else cls.Mode.NoCutoff
        radii = None
        for salt, kappa in enumerate([0.0, 0.125]):
            gb = cls(
                [1.5, 1.7, 1.45, 1.6],
                [0.8, 0.9, 0.78, 0.85],
                mode,
                8 * periodic,
                1.7,
                13.5,
                gamma=0 if polar_only else 28.3919551 / (4 * math.pi),
                kappa=kappa,
            )
            driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(8 if periodic else 12, 0.5))
            driver.set_evaluator(gb).run(frame)
            forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
            expected = _PINS[model, periodic, salt]
            np.testing.assert_allclose(
                np.r_[frame.meta["energy"], forces.ravel()], expected[polar_only], rtol=1e-8, atol=0
            )
            assert np.linalg.norm(forces[3]) > 0
            assert gb.polar_energy == pytest.approx(expected[1, 0], rel=1e-8, abs=0)
            assert gb.ace_energy == pytest.approx(0 if polar_only else expected[0, 0] - expected[1, 0], rel=1e-8, abs=0)
            np.testing.assert_array_equal(np.sort(gb.radius_tags), np.sort(tags))
            current = gb.born_radii[np.argsort(gb.radius_tags)]
            if radii is not None:
                np.testing.assert_array_equal(current, radii)
            radii = current

    @pytest.mark.parametrize("cls", _MODELS)
    @pytest.mark.parametrize("kappa", [0.0, 0.125])
    def test_run_requires_all_unwrapped_pairs_even_when_neutral(cls, kappa):
        gb = cls([1.5], [0.8], kappa=kappa)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0.5))
        with pytest.raises(ValueError, match="whole solute"):
            driver.set_evaluator(gb).run(_frame(distance=17, charge=0.0))
