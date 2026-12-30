"""Four-component energies and nuclear attraction in j-spinor order."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

if has_domain("hf"):

    @pytest.mark.parametrize("exponents", [{0: 1.0}, {119: 1.0}, {1: 0.0}, {1: -1.0}, {1: np.nan}, {1: np.inf}])
    def test_invalid_nuclei(exponents):
        with pytest.raises(ValueError, match="nuclear_exponents"):
            atv.scf.DHF("6-31G", nuclear_exponents=exponents)

    @pytest.mark.parametrize("threshold", [0.0, -1.0, np.nan, np.inf])
    def test_invalid_residual(threshold):
        with pytest.raises(ValueError, match="residual"):
            atv.scf.DHF("6-31G", residual=threshold)

    @pytest.fixture
    def hcl():
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array([17, 1], dtype=np.uint32))
        for axis, x in zip("xyz", [0.65, 0.8, 2.17], strict=True):
            atoms.insert(axis, np.array([0.0, x]) / 1.8897261245650618)
        frame["atoms"] = atoms
        return frame

    def test_finite_energy(hcl):
        # PySCF 2.15.1 DHF/6-31G, hcl() in Bohr, core guess, SSLL only,
        # ssss_approx=None, full metric (1e-9), conv_check=False, same thresholds.
        method = atv.scf.DHF("6-31G", tol=1e-11, residual=1e-8, nuclear_exponents={17: 4e8, 1: 2e9}, with_ssss=False)
        assert not method.with_ssss
        assert method.residual == 1e-8
        result = method.calc_energy(hcl)
        assert result.converged
        assert abs(result.energy_ha + 461.464526976805) < 1e-7
        assert abs(hcl.meta["energy"] - result.energy_ha * 27.211386245988) < 1e-8

    def test_point_limit_and_ownership(hcl):
        point = atv.scf.DHF("6-31G")
        assert point.nuclear_exponents == {} and point.residual is None
        v, w = point.nuclear_attraction(hcl)
        assert v.dtype == w.dtype == np.complex128
        assert v.shape == w.shape == (30, 30)
        tight = atv.scf.DHF("6-31G", nuclear_exponents={17: 1e22, 1: 1e22})
        other_v, other_w = tight.nuclear_attraction(hcl)
        np.testing.assert_allclose(v, other_v, atol=1e-8, rtol=0)
        np.testing.assert_allclose(w, other_w, atol=1e-8, rtol=0)
        v[:] = 0
        assert not np.shares_memory(v, w)
        np.testing.assert_allclose(point.nuclear_attraction(hcl)[0], other_v, atol=1e-8, rtol=0)

    def test_attraction_converts_frame_lengths(hcl):
        method = atv.scf.DHF("6-31G", nuclear_exponents={17: 4e8})
        expected = method.nuclear_attraction(hcl)
        for axis in "xyz":
            hcl["atoms"][axis] = np.asarray(hcl["atoms"][axis]) / 10
        hcl.meta["units_style"] = "nano"
        got = method.nuclear_attraction(hcl)
        np.testing.assert_allclose(got, expected, atol=1e-8, rtol=0)
        assert hcl.meta["units_style"] == "nano"

    def test_residual_prevents_early_energy_exit(hcl):
        # The loose energy criterion alone accepts the third iterate.
        method = atv.scf.DHF("6-31G", tol=100.0, max_iter=3, residual=1e-8)
        with pytest.raises(RuntimeError, match="did not converge"):
            method.calc_energy(hcl)

    # PySCF 2.15.1 DHF/6-31G, neutral point nuclei, Bohr. kernel(dm0=init_guess_by_1e()),
    # full metric (1e-9), with_ssss=True, conv_check=False, tol=1e-11, grad=1e-8.
    @pytest.mark.parametrize(
        "numbers,positions,reference",
        [
            ([2], [[0, 0, 0]], -2.8552848241461866),
            ([9, 1], [[0, 0, 0], [0.4, 0.65, 1.55]], -100.07404902071546),
            ([9, 1] * 2, [[x, 0, z] for x in (0, 7.5) for z in (0, 1.73)], -200.14625717313217),
        ],
    )
    @pytest.mark.parametrize("style", ["electron", "electronic"])
    def test_point_energy(numbers, positions, reference, style):
        frame = molpy.Frame()
        frame.meta["units_style"] = style
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
        length = 1.0 if style == "electron" else 1 / 1.8897261245650618
        for axis, column in zip("xyz", np.array(positions).T, strict=True):
            atoms.insert(axis, column * length)
        frame["atoms"] = atoms
        method = atv.scf.DHF("6-31G", tol=1e-11, residual=1e-8, max_iter=200)
        assert method.with_ssss
        result = method.calc_energy(frame)
        assert result.converged
        assert result.energy_ha == pytest.approx(reference, abs=1e-8, rel=0)
        factor = 1.0 if style == "electron" else 27.211386245988
        for key in ("energy", "energy_electronic"):
            assert frame.meta[key] / factor == pytest.approx(reference, abs=1e-8, rel=0)

    def test_nonconvergence_preserves_energies(hcl):
        hcl.meta["energy"] = 7.0
        hcl.meta["energy_electronic"] = -11.0
        with pytest.raises(RuntimeError, match="did not converge"):
            atv.scf.DHF("6-31G", max_iter=1).calc_energy(hcl)
        assert hcl.meta["energy"] == 7.0
        assert hcl.meta["energy_electronic"] == -11.0
