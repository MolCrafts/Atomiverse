"""Python contracts for the two typed KS Hessians."""

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

if extension_available() and hasattr(_cpp, "RKS"):
    from atomiverse.scf import RHF, RKS, UHF, UKS

    @pytest.fixture
    def molecule():
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
        for key in ("x", "y", "z", "fx", "fy", "fz"):
            atoms.insert(key, np.array([0.0, 0.74]) if key == "z" else np.full(2, 0.2))
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        return frame

    def test_hessian_dispatch():
        assert hasattr(RKS, "hessian") and hasattr(UKS, "hessian")
        assert not hasattr(RHF, "hessian") and not hasattr(UHF, "hessian")

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_hessian_owns_matrix_and_only_publishes_energy(molecule, unrestricted):
        method = (
            UKS("STO-3G", 1, 0, "LSDA", charge=1)
            if unrestricted
            else RKS("STO-3G", "LSDA")
        )
        columns = {
            key: np.array(molecule["atoms"][key]).copy()
            for key in ("x", "y", "z", "fx", "fy", "fz")
        }
        matrix = method.hessian(molecule)
        assert method.converged()
        assert molecule.meta["energy"] == pytest.approx(
            method.energy() * 27.211386245988
        )
        for key, values in columns.items():
            np.testing.assert_array_equal(molecule["atoms"][key], values)
        snapshot = matrix.copy()
        matrix[0, 0] += 1
        other = method.hessian(molecule)
        del method, molecule
        assert matrix.dtype == np.float64 and matrix.shape == (6, 6)
        assert np.isfinite(matrix).all()
        assert matrix[0, 0] == snapshot[0, 0] + 1
        assert not np.shares_memory(matrix, other)
        np.testing.assert_allclose(other, other.T, atol=1e-8, rtol=0)

    def test_hessian_requires_frame():
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            RKS("STO-3G", "LSDA").hessian(object())

    def test_hessian_rejects_bad_occupations(molecule):
        with pytest.raises(ValueError, match="n_alpha"):
            UKS("STO-3G", 1, 0, "LSDA").hessian(molecule)

    def test_hessian_does_not_publish_unconverged_results(molecule):
        molecule.meta["energy"] = 12.5
        with pytest.raises(RuntimeError, match="converge"):
            RKS("6-31G", "LSDA", max_iter=1).hessian(molecule)
        assert molecule.meta["energy"] == 12.5
