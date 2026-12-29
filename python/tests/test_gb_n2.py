"""GB-Neck2 through Evaluate, with explicit signed screens and shuffled tags."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp
from gb_obc_helpers import _frame

GbN2 = atv.potentials.GbN2


def test_constructor_exposes_read_only_parameters():
    tables = {
        "radii": [1.17, 1.8],
        "scales": [1.42, -0.7],
        "alpha": [1.0, 0.7],
        "beta": [0.8, 0.5],
        "gamma": [0.4, 0.2],
    }
    gb = GbN2(**tables)
    assert gb.cutoff is None
    assert gb.ace is True
    options = {"mode": GbN2.Mode.CutoffPeriodic, "cutoff": 9.5, "solute": 2.0, "solvent": 60.0, "ace": False}
    gb = GbN2(**tables, **options)
    for key, value in (tables | options).items():
        assert getattr(gb, key) == value
        with pytest.raises(AttributeError):
            setattr(gb, key, value)
    gb.radii[0] = 2.0
    assert gb.radii == tables["radii"]


def test_constructor_rejects_unsupported_salt_and_surface():
    args = ([1.5], [0.8], [1], [0.8], [0.4])
    with pytest.raises(TypeError):
        GbN2(*args, kappa=0.2)
    with pytest.raises(TypeError):
        GbN2(*args, ace="LCPO")


def test_run_requires_a_registered_list():
    frame = _frame()
    frame.box = molpy.Box.cube(20, pbc=[False] * 3)
    gb = GbN2([1.5], [0.8], [1], [0.8], [0.4])
    with pytest.raises(RuntimeError, match=r"[Nn]eighbor"):
        atv.Evaluate(units="real").set_evaluator(gb).run(frame)


if hasattr(_cpp._Evaluate, "set_neighbor"):
    # OpenMM 8.6.1.dev-b399af4 Reference, GBSAGBn2Force, kappa=0, eps=1/78.5.
    # Both polar terms use 138.93545764498222 kJ nm/mol/e² in real units.
    # Rows contain endpoint flag, periodic flag, group (polar, total, ACE alone),
    # xyz (nm), getPotentialEnergy (kJ/mol), getForces (kJ/mol/nm). Positions
    # bracket containment, overlap, neck and cutoff edges by 1e-6 nm.
    PINS = np.load(Path(__file__).parents[2] / "tests/data/reference/gb_n2.npy")

    @pytest.mark.parametrize("index", range(len(PINS)))
    def test_run_matches_screening_and_radius_response(index):
        row = PINS[index]
        endpoint, periodic, group = row[:3]
        xyz = row[3:12].reshape(3, 3) * 10
        if not periodic:
            xyz += 8
        frame = molpy.Frame()
        frame.meta["units_style"] = "real"
        frame.box = molpy.Box.cube(25, pbc=[bool(periodic)] * 3)
        atoms = molpy.Block()
        for key, values in zip("xyz", xyz.T, strict=True):
            atoms.insert(key, values.copy())
        atoms.insert("tag", np.array([12, 7, 19], dtype=np.int32))
        atoms.insert("charge", np.zeros(3) if group == 2 else np.array([0.34, -0.51, 0.0]))
        atoms.insert("type_id", np.arange(3, dtype=np.uint64))
        frame["atoms"] = atoms
        gb = GbN2(
            [1.0, 2.0, 1.8] if endpoint else [1.17, 1.775, 1.8],
            [1.425952, 1.058554, -0.703469],
            [0.78844, 0.733756, 0.867814],
            [0.798699, 0.506378, 0.876635],
            [0.437334, 0.205844, 0.387882],
            mode=GbN2.Mode.CutoffPeriodic if periodic else GbN2.Mode.NoCutoff,
            cutoff=10.0 if periodic else None,
            ace=bool(group),
        )
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(10 if periodic else 12, 0))
        driver.set_evaluator(gb).run(frame)
        np.testing.assert_array_equal(frame["atoms"]["tag"], [12, 7, 19])
        assert frame.meta["energy"] == pytest.approx(row[12] / 4.184, rel=1e-8, abs=0)
        forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
        np.testing.assert_allclose(forces.ravel(), row[13:] / 41.84, rtol=1e-8, atol=0)
        if group == 0:
            assert gb.ace_energy == 0
        if group == 2:
            assert gb.polar_energy == 0

    def test_run_requires_a_complete_open_list():
        frame = _frame()
        frame.box = molpy.Box.cube(20, pbc=[False] * 3)
        gb = GbN2([1.5], [0.8], [1], [0.8], [0.4])
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(2, 0))
        with pytest.raises(ValueError, match="entire open solute"):
            driver.set_evaluator(gb).run(frame)

    def test_run_rejects_skin_as_cutoff_coverage():
        gb = GbN2([1.5], [0.8], [1], [0.8], [0.4], GbN2.Mode.CutoffPeriodic, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(4.5, 0.5))
        with pytest.raises(RuntimeError, match="Verlet skin is not interaction coverage"):
            driver.set_evaluator(gb).run(_frame())

    def test_run_requires_whole_open_geometry_and_charge():
        gb = GbN2([1.5], [0.8], [1], [0.8], [0.4])
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0)).set_evaluator(gb)
        with pytest.raises(RuntimeError, match="charge"):
            driver.run(_frame(missing="charge"))
        with pytest.raises(ValueError, match="nonperiodic"):
            driver.run(_frame())

    def test_run_refreshes_radii_and_excludes_cutoff_boundary():
        gb = GbN2([1.5], [0.8], [1], [0.8], [0.4], GbN2.Mode.CutoffNonPeriodic, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0)).set_evaluator(gb)
        frame = _frame(distance=5)
        driver.run(frame)
        for key in ("fx", "fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][key], 0)
        tags, radii = gb.radius_tags, gb.born_radii
        np.testing.assert_array_equal(tags, [12, 7])
        driver.run(_frame(distance=3, charge=0.0))
        np.testing.assert_allclose(radii, 1.5 - 0.195141, rtol=1e-14)
        assert np.all(gb.born_radii > radii)
        assert gb.polar_energy == 0

    @pytest.mark.parametrize("fault", ["type", "charge", "coincident", "width"])
    def test_run_rejects_invalid_particle_data_or_periodic_cell(fault):
        frame = _frame(distance=0.0 if fault == "coincident" else 3.0)
        if fault == "type":
            frame["atoms"]["type_id"] = np.array([1, 0], dtype=np.uint64)
        if fault == "charge":
            frame["atoms"]["charge"] = np.array([np.nan, -1.0])
        if fault == "width":
            frame.box = molpy.Box.cube(9.0)
        gb = GbN2([1.5], [0.8], [1], [0.8], [0.4], GbN2.Mode.CutoffPeriodic, 5)
        driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0))
        with pytest.raises((ValueError, RuntimeError), match=r"types|charge|distinct|width|cutoff"):
            driver.set_evaluator(gb).run(frame)
