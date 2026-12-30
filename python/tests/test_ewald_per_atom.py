"""Direct Ewald site energy and raw reciprocal virial through Evaluate."""

from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy
from atomiverse._binding import _cpp

pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# LAMMPS 2025.7.22.4.0, units lj, run 0, thermo_modify norm no.
# lepton/coul 10 ewald, qi*qj*erfc(0.3*r)/r, gewald .3, kmax/ewald 10 10 10.
# Rows sorted by id: id, pe/atom kspace, minus stress/atom NULL kspace, fx fy fz.
# Same positions and charges as below. Totals: pe, elong, volume times pressure tensor.
REFERENCE = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/ewald_per_atom.npy")
TOTALS = [
    (
        -0.358745464771635,
        -0.33687120253863645,
        [
            -0.2614471507023881,
            -0.03767519453972061,
            -0.059623661142242226,
            0.015500646755210542,
            -0.06517420297381303,
            0.008868118165329687,
        ],
    ),
    (
        -0.35865436702800396,
        -0.3367801047950054,
        [
            -0.26192157608057187,
            -0.037085399029779094,
            -0.059647934066037016,
            0.017411582897613312,
            -0.06715460973719517,
            0.008843618775633758,
        ],
    ),
    (
        -0.36208614431490993,
        -0.34096765022701625,
        [
            -0.26666152917055974,
            -0.033407921474791484,
            -0.061486551235249085,
            0.015351392498583288,
            -0.07226889173359498,
            0.011663712437277735,
        ],
    ),
]
XYZ = np.array([[3, 3, 3], [6.4, 4.1, 3.6], [8.2, 7.5, 6.1], [13.3, 5.2, 9.2], [21.8, 4.1, 5.6], [16, 16, 19]])
KEYS = ["ewald_energy", *["ewald_virial_" + d for d in ("xx", "yy", "zz", "xy", "xz", "yz")]]
# Exact SI definitions of the elementary charge and Avogadro constant, 4184 J/kcal.
KCAL_PER_MOL_PER_EV = 1.602176634e-19 * 6.02214076e23 / 4184


@pytest.fixture
def ions():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(24.0)
    atoms = molpy.Block()
    order = np.array([4, 2, 5, 0, 3, 1], dtype=np.int32)
    for axis, values in zip("xyz", XYZ.T, strict=True):
        atoms.insert(axis, values[order])
    atoms.insert("charge", np.array([1.0, -0.5, 0.75, -1.5, 0.25, 0.0])[order])
    atoms.insert("tag", order + 1)
    atoms.insert("mass", np.ones(6))
    atoms.insert("type_id", np.zeros(6, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def evaluate(*, per_atom=True, units="lj"):
    sim = atv.Evaluate(units=units)
    sim.set_neighbor(atv.neighbor.NeighborList(10.0, 0.5))
    sim.set_evaluator(atv.longrange.CoulLong(0.3, 10.0))
    accuracy = np.exp(-1.00001 * (np.pi * 10 / (24 * 0.3)) ** 2)
    sim.set_evaluator(atv.longrange.KSpaceEwald(0.3, accuracy), per_atom=per_atom)
    return sim


def test_run_site_results_by_tag_on_reused_frame(ions):
    sim = evaluate()
    tags = ions["atoms"]["tag"].copy()
    for i, (pe, elong, pressure_volume) in enumerate(TOTALS):
        if i == 1:
            ions.box = molpy.Box.from_lengths_tilts([24.0] * 3, [1.2, -0.8, 0.7])
        if i == 2:
            ions["atoms"]["charge"][0] += 0.375
        sim.run(ions)
        atoms = ions["atoms"]
        np.testing.assert_array_equal(atoms["tag"], tags)
        values = np.column_stack([atoms[key] for key in ["tag", *KEYS, "fx", "fy", "fz"]])
        expected = REFERENCE[i, tags - 1]
        nonzero = expected != 0
        np.testing.assert_allclose(values[nonzero], expected[nonzero], rtol=1e-8, atol=0)
        np.testing.assert_allclose(values[~nonzero], 0.0, atol=1e-12)
        assert values[:, 1].sum() == pytest.approx(elong, rel=1e-8, abs=0)
        assert ions.meta["energy"] == pytest.approx(pe, rel=1e-8, abs=0)
        stress = np.array(pressure_volume)
        stress[:3] -= np.pi * atoms["charge"].sum() ** 2 / (2 * 24**3 * 0.3**2)
        np.testing.assert_allclose(ions.meta["stress"], stress, rtol=1e-8, atol=0)


def test_convert_scales_site_results_and_preserves_source(ions):
    atv.units.annotate(ions, "metal")
    evaluate(units="metal").run(ions)
    original = {key: ions["atoms"][key].copy() for key in KEYS}
    converted = atv.units.convert(ions, "real")
    assert ions.meta["units_style"] == "metal"
    assert converted.meta["units_style"] == "real"
    for key, values in original.items():
        np.testing.assert_array_equal(ions["atoms"][key], values)
        np.testing.assert_allclose(converted["atoms"][key], values * KCAL_PER_MOL_PER_EV, rtol=1e-12, atol=0)


def test_convert_rejects_unknown_site_column(ions):
    atv.units.annotate(ions, "metal")
    ions["atoms"].insert("ewald_virial_unknown", np.ones(len(XYZ)))
    with pytest.raises(RuntimeError, match=r"unsupported column 'atoms\.ewald_virial_unknown'"):
        atv.units.convert(ions, "real")


def test_run_writes_site_results_in_frame_units(ions):
    atv.units.annotate(ions, "real")
    evaluate(units="metal").run(ions)
    assert ions.meta["units_style"] == "real"
    # Reduced Coulomb pins above times k_e in eV Å/e² and the SI eV to kcal/mol factor.
    scale = 14.399645478487878 * KCAL_PER_MOL_PER_EV
    expected = REFERENCE[0, ions["atoms"]["tag"] - 1, 1:8]
    values = np.column_stack([ions["atoms"][key] for key in KEYS])
    np.testing.assert_allclose(values, expected * scale, rtol=1e-8, atol=0)


def test_run_disabled_clears_site_outputs(ions):
    evaluate().run(ions)
    assert all(key in ions["atoms"] for key in KEYS)
    evaluate(per_atom=False).run(ions)
    assert not any(key in ions["atoms"] for key in KEYS)
    assert ions.meta["energy"] == pytest.approx(TOTALS[0][0], rel=1e-8, abs=0)


def test_run_missing_input_clears_site_outputs(ions):
    sim = evaluate()
    sim.run(ions)
    del ions["atoms"]["charge"]
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(ions)
    assert not any(key in ions["atoms"] for key in KEYS)


def test_set_evaluator_rejects_incompatible_site_requests():
    sim = atv.Evaluate(units="lj")
    with pytest.raises(ValueError, match="per_atom"):
        sim.set_evaluator(atv.longrange.CoulLong(0.3, 10.0), per_atom=True)
    with pytest.raises(ValueError, match="per_atom"):
        sim.set_evaluator(atv.longrange.KSpaceEwald(0.3), multipoles=True, per_atom=True)
    with pytest.raises(ValueError, match="per-atom output requires a 3D cell"):
        sim.set_evaluator(atv.longrange.KSpaceEwald(0.3, slab_factor=3.0), per_atom=True)
