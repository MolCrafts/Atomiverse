"""Molecular 3ob entry points and Frame publication."""

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as av
import molpy


@pytest.fixture
def water():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 0.98, -0.26]))
    atoms.insert("y", np.array([0.0, 0.02, 0.96]))
    atoms.insert("z", np.array([0.0, -0.03, 0.12]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


def test_run_requires_explicit_derivatives(water):
    method = av.DFTB3(av.DftbSkSet.threeob)
    with pytest.raises(ValueError, match="hubbard_du_ha"):
        method.run(water)


def test_forces_overwrite_and_run_preserves_force_columns(water):
    method = av.DFTB3(av.DftbSkSet.threeob)
    method.hubbard_du_ha = av.k3obHubbardDerivsHa
    method.scc_tol = 1e-10
    method.max_scc = 200
    method.mix_beta = 0.65
    force = method.forces(water)
    assert force.shape == (3, 3)
    assert np.linalg.norm(force) > 0.1
    assert water["atoms"]["charge"][0] < 0
    energy = water.meta["energy"]
    np.testing.assert_allclose(method.forces(water), force, atol=1e-9)
    method.run(water)
    assert water.meta["energy"] == pytest.approx(energy, abs=1e-10)
    assert 0 < method.last_scc_iterations() <= method.max_scc
    assert method.last_scc_residual() < method.scc_tol
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(water["atoms"]["f" + axis], force[:, i], atol=1e-7)
