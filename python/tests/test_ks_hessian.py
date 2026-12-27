"""Python contracts for the two typed KS Hessians."""

import re

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

if extension_available() and hasattr(_cpp, "RKS"):
    from atomiverse.scf import Hessian, RKS, UKS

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
        for ks in (RKS("STO-3G", "LSDA"), UKS("STO-3G", 1, 0, "LSDA")):
            assert callable(Hessian(ks).run)
        with pytest.raises(TypeError):
            Hessian(object())

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_hessian_owns_matrix_and_only_publishes_energy(molecule, unrestricted):
        method = (
            UKS("STO-3G", 1, 0, "LSDA", charge=1)
            if unrestricted
            else RKS("STO-3G", "LSDA")
        )
        columns = {
            key: np.array(molecule["atoms"][key])
            for key in ("x", "y", "z", "fx", "fy", "fz")
        }
        driver = Hessian(method)
        matrix = driver.run(molecule)
        assert method.converged()
        assert molecule.meta["energy"] == pytest.approx(
            method.energy() * 27.211386245988
        )
        for key, values in columns.items():
            np.testing.assert_array_equal(molecule["atoms"][key], values)
        snapshot = matrix.copy()
        matrix[0, 0] += 1
        del method
        other = driver.run(molecule)
        del driver, molecule
        assert matrix.dtype == np.float64 and matrix.shape == (6, 6)
        assert np.isfinite(matrix).all()
        assert matrix[0, 0] == snapshot[0, 0] + 1
        assert not np.shares_memory(matrix, other)
        np.testing.assert_allclose(other, other.T, atol=1e-8, rtol=0)

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_hessian_respects_zero_eri_cache_budget(molecule, unrestricted, capfd):
        method = (
            UKS("STO-3G", 1, 1, "PBE0") if unrestricted else RKS("STO-3G", "PBE0")
        )
        method.max_memory_mb = 0
        Hessian(method).run(molecule)
        log = capfd.readouterr()
        # H2 has twelve displacements, plus the initial and restored reference.
        assert re.findall(r"cache_bytes=(\d+)", log.out + log.err) == ["0"] * 14

    @pytest.mark.parametrize("unrestricted", [False, True])
    @pytest.mark.parametrize("shift", [0.0, 0.2])
    def test_hessian_propagates_level_shift(molecule, unrestricted, shift, capfd):
        method = UKS("STO-3G", 1, 1, "LSDA") if unrestricted else RKS("STO-3G", "LSDA")
        method.level_shift = shift
        Hessian(method).run(molecule)
        log = capfd.readouterr()
        # The converged Hessian alone cannot reveal a dropped virtual shift.
        shifts = re.findall(r"level_shift_ha=([0-9.eE+-]+)", log.out + log.err)
        assert [float(value) for value in shifts] == [shift] * 14

    def test_hessian_requires_frame():
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            Hessian(RKS("STO-3G", "LSDA")).run(object())

    def test_hessian_rejects_bad_occupations(molecule):
        with pytest.raises(ValueError, match="n_alpha"):
            Hessian(UKS("STO-3G", 1, 0, "LSDA")).run(molecule)

    def test_hessian_does_not_publish_unconverged_results(molecule):
        molecule.meta["energy"] = 12.5
        with pytest.raises(RuntimeError, match="converge"):
            Hessian(RKS("6-31G", "LSDA", max_iter=1)).run(molecule)
        assert molecule.meta["energy"] == 12.5
