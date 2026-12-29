"""Uniform-field response of one neutral Gaussian electrode."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

FIELD = (0.08, -0.03, 0.12)  # V/Å


@pytest.mark.parametrize("sign", [1, -1, 0])
@pytest.mark.parametrize("applied", [True, False])
def test_run_neutral_dimer_in_uniform_field(sign, applied):
    # Dufils et al., PRL 123, 195501 (2019) and Reed et al., JCP 126, 084704 (2007).
    # Both ion potentials cancel. For d=3 Å, eta=1.2/Å, k=8.9875517923e9 * 1.602176634e-19 / 1e-10,
    # s = E·(1,2,2) / (2 k [eta sqrt(2/pi) - erf(eta d/sqrt(2))/d]).
    s = sign * 0.014462520427718567
    expected = np.array([-s, s, 0.5, -0.5])
    field = tuple(sign * component for component in FIELD)
    force_field = field if applied else (0.0, 0.0, 0.0)
    xyz = np.array([[9.5, 9, 9], [10.5, 11, 11], [12, 9, 10], [8, 11, 10]])
    charges = []
    for psi in (0.0, 1.25):
        frame = molpy.Frame()
        atoms = molpy.Block()
        for axis, column in zip("xyz", xyz.T, strict=True):
            atoms.insert(axis, column.copy())
        atoms.insert("mass", np.ones(4))
        atoms.insert("type_id", np.array([1, 1, 2, 2], dtype=np.uint32))
        atoms.insert("charge", np.array([0.0, 0.0, 0.5, -0.5]))
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        atv.units.annotate(frame, "metal")

        bo = atv.md.ConstPotBO(eta=1.2)
        bo.add_electrode(1, psi)
        bo.set_neutrality("electrodes")
        bo.set_field(*field)
        sim = atv.md.MD(dt=0.001, units="metal")
        sim.set_observer(bo)
        sim.set_evaluator(atv.md.FixEfield(*force_field))
        sim.run(frame, 0)

        atoms = frame["atoms"]
        q = np.array(atoms["charge"])
        charges.append(q)
        np.testing.assert_allclose(q[:2], expected[:2], rtol=1e-8, atol=0 if sign else 1e-12)
        np.testing.assert_array_equal(q[2:], expected[2:])
        assert abs(q[:2].sum()) < 1e-12
        assert abs(bo.total_charge(0)) < 1e-12
        assert bo.neutrality_residual < 1e-12
        forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
        np.testing.assert_allclose(
            forces, np.outer(expected, force_field), rtol=1e-8, atol=0 if applied and sign else 1e-12
        )
    np.testing.assert_allclose(charges[1], charges[0], atol=1e-12, rtol=0)


def test_set_field_keywords_and_read_only_components():
    bo = atv.md.ConstPotBO(1.2)
    assert (bo.Ex, bo.Ey, bo.Ez) == (0, 0, 0)
    bo.set_field(Ez=0.12, Ex=0.08, Ey=-0.03)
    assert (bo.Ex, bo.Ey, bo.Ez) == FIELD
    for component in ("Ex", "Ey", "Ez"):
        with pytest.raises(AttributeError):
            setattr(bo, component, 0.0)


@pytest.mark.parametrize("bad", [(np.nan, 0, 0), (0, np.inf, 0), (0, 0, -np.inf)])
def test_set_field_rejects_nonfinite_without_mutation(bad):
    bo = atv.md.ConstPotBO(1.2)
    bo.set_field(*FIELD)
    with pytest.raises(ValueError, match="finite"):
        bo.set_field(*bad)
    assert (bo.Ex, bo.Ey, bo.Ez) == FIELD


def test_set_field_requires_zero_for_slab():
    bo = atv.md.ConstPotBO(1.2, 0.25, 15, 1e-18)
    bo.set_field(0, 0, 0)
    with pytest.raises(ValueError, match="slab"):
        bo.set_field(*FIELD)
    assert (bo.Ex, bo.Ey, bo.Ez) == (0, 0, 0)


def test_set_field_rejects_changes_while_attached():
    bo = atv.md.ConstPotBO(1.2)
    bo.set_field(*FIELD)
    sim = atv.md.MD(units="metal").set_observer(bo)
    with pytest.raises(ValueError, match=r"before MD\.set_observer"):
        bo.set_field(0, 0, 0)
    assert (bo.Ex, bo.Ey, bo.Ez) == FIELD
    del sim
    bo.set_field(0, 0, 0)
    assert (bo.Ex, bo.Ey, bo.Ez) == (0, 0, 0)
