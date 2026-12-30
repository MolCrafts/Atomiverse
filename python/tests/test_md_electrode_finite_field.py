"""Uniform fields on a neutral Gaussian electrode and an open-z capacitor."""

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


@pytest.mark.parametrize("bad", [(1, 0, 0), (0, 1, 0), FIELD, (0, 0, np.nan), (0, 0, -np.inf)])
def test_set_field_requires_finite_normal_field_for_slab(bad):
    bo = atv.md.ConstPotBO(1.2, 0.25, 15, 1e-18)
    bo.set_field(0, 0, 0.125)
    with pytest.raises(ValueError, match="in-plane" if np.isfinite(bad).all() else "finite"):
        bo.set_field(*bad)
    assert (bo.Ex, bo.Ey, bo.Ez) == (0, 0, 0.125)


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


def _capacitor(ion, ez, shift, applied, bias=0.0):
    n = 3 if ion else 2
    z = np.array([7.0, 13.0, 10.0])[:n] + shift
    atoms = molpy.Block()
    for axis in "xy":
        atoms.insert(axis, np.ones(n))
        atoms.insert("i" + axis, np.zeros(n, dtype=np.int32))
    atoms.insert("z", z % 20)
    atoms.insert("iz", (z // 20).astype(np.int32))
    atoms.insert("type_id", np.arange(1, n + 1, dtype=np.uint32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("charge", np.array([0.0, 0.0, ion])[:n])
    frame = molpy.Frame()
    frame["atoms"] = atoms
    frame.box = molpy.Box.from_lengths_tilts([2, 2, 20], [0, 0, 0])
    atv.units.annotate(frame, "metal")
    bo = atv.md.ConstPotBO(0.2, 0.4, 9, 1e-20)
    bo.add_electrode(1, 0)
    bo.add_electrode(2, bias)
    bo.set_field(0, 0, ez)
    sim = atv.md.MD(dt=0.001, units="metal").set_observer(bo)
    if applied:
        sim.set_evaluator(atv.md.FixEfield(0, 0, ez))
    sim.run(frame, 0)
    return frame, bo


def _check_pin(actual, expected):
    expected = np.asarray(expected)
    zero = expected == 0
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual[zero], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[~zero], expected[~zero], rtol=1e-8, atol=0)


@pytest.mark.parametrize("ion", [0.0, 0.125])
@pytest.mark.parametrize("shift", [0.0, 9.0])
def test_run_open_z_capacitor(ion, shift):
    # Reed et al. Gaussian densities and Dufils et al. field coupling (citations above).
    # Convolution of the planar Poisson kernel -B|z|, B=2πk/4, k=8.9875517923e9*1.602176634e-9,
    # gives G(x)=-B[x erf(βx)+exp(-β²x²)/(β√π)], β=0.2/√2 for two sites, 0.2 for an ion.
    # The first nonzero mode has g=π. Summing 8n modes per square shell with the bound
    # B exp(-g²/(4β²)) for G' (divide by g for G) leaves <1e-23 in metal units.
    a, c = -90.23639625260039, -148.40322431014894  # G(0), G(6)
    b = -10.686521423765678 if ion else 0.0  # ion * G(3)
    # Q = -ion/2 ± s. The variable energy (a-c)s² - 6 Ez s gives s = 3 Ez/(a-c).
    # Forces use G'(x)=-B erf(βx). Reversing Ez reflects the cell about its midpoint.
    baseline = 0.0
    for sign in (0, 1, -1):
        ez = sign * 0.125
        s = sign * 0.006446973516056024
        q = np.array([-ion / 2 - s, -ion / 2 + s, ion])[: 3 if ion else 2]
        if ion:
            fz = np.array([0.050417236827938874, -0.028403132370204285, -0.02201410445773459])
            if not sign:
                fz = np.array([0.038686422933756, -0.038686422933756, 0.0])
        else:
            fz = abs(sign) * np.array([0.0007237616653155824, -0.0007237616653155824])
        if sign < 0:
            fz = -fz
            fz[[0, 1]] = fz[[1, 0]]
        offset = b - ion * (a + c) / 2 - ez * (10 + shift)
        energies, forces = [], []
        for applied in (False, True):
            frame, bo = _capacitor(ion, ez, shift, applied)
            atoms = frame["atoms"]
            charges = np.asarray(atoms["charge"])
            _check_pin(charges, q)
            _check_pin([bo.total_charge(0), bo.total_charge(1)], q[:2])
            _check_pin([charges.sum(), bo.neutrality_residual, bo.constrained_residual], np.zeros(3))
            _check_pin(bo.last_matrix, [a, c, c, a])
            _check_pin(bo.ion_potentials, [b, b])
            _check_pin([bo.potential_offset, bo.solve_residual], [offset, abs(offset)])
            matrix = np.reshape(bo.last_matrix, (2, 2))
            error = matrix @ charges[:2] + bo.ion_potentials - ez * (np.array([7, 13]) + shift)
            np.testing.assert_allclose(error, bo.potential_offset, atol=1e-12, rtol=0)
            energies.append(frame.meta["energy"])
            forces.append(np.asarray(atoms["fz"]))
            _check_pin(forces[-1], fz + (ez * q if applied else 0))
            np.testing.assert_allclose([atoms["fx"], atoms["fy"]], 0, rtol=0, atol=1e-12)
        _check_pin(forces[1] - forces[0], ez * q)
        _check_pin(energies[1] - energies[0], -6 * ez * s)
        # Subtraction cancels the field-independent point-ion self term.
        if ion and not sign:
            baseline = energies[0]
        delta = (a - c) * s**2
        _check_pin(np.array(energies) - baseline, [delta, -delta])


def test_run_slab_superposes_bias_and_normal_field():
    # A 0.75 V bias doubles the 0.125 V/Å drop across 6 Å.
    frame, bo = _capacitor(0.0, 0.125, 0, True, bias=0.75)
    s = 2 * 0.006446973516056024
    _check_pin(frame["atoms"]["charge"], [-s, s])
    _check_pin(bo.potential_offset, -1.625)
    # Coulomb energy cancels field work here. Voltage-source work is separate.
    _check_pin(frame.meta["energy"], 0.0)
