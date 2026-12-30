"""DFTB2 k mesh validation and periodic result layout."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


@pytest.fixture
def hydrogen():
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.ones(2, dtype=np.uint32),
                "x": np.array([0.0, 0.8]),
                "y": np.zeros(2),
                "z": np.zeros(2),
            }
        }
    )
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "electronic"
    return frame


def _cluster(**identity):
    return atv.semiempirical.DFTB2(
        atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster, **identity
    )


def test_invalid_subdivision():
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    with pytest.raises(ValueError, match="k mesh axis"):
        method.set_k_points(atv.semiempirical.MonkhorstPack((3, 0, 1)))


def test_periodic_results(hydrogen):
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1), time_reversal=False))
    assert method.calc_forces(hydrogen).shape == (2, 3)
    stress = method.calc_stress(hydrogen)
    assert len(stress) == 6
    np.testing.assert_array_equal(stress, method.last_stress())


def test_gamma_tensor_shear(hydrogen):
    hydrogen["atoms"]["y"][1] = -0.4
    hydrogen["atoms"]["z"][1] = 0.2
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    stress = method.calc_stress(hydrogen)
    assert abs(stress[0]) > 1e-6
    # The isolated bond virial is proportional to (1, -1/2, 1/4) outer itself.
    np.testing.assert_allclose(
        stress,
        stress[0] * np.array([1, 0.25, 0.0625, -0.5, 0.25, -0.125]),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(stress, method.last_stress())


def test_thermal_restrictions_and_failed_solve(hydrogen):
    with pytest.raises(ValueError, match="closed shell"):
        atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, multiplicity=3, electronic_temperature=30000)
    d = _cluster(electronic_temperature=30000)
    with pytest.raises(AttributeError):
        d.electronic_temperature = 0
    with pytest.raises(ValueError, match="zero electronic temperature"):
        d.td_casida(hydrogen, 1)
    d.calc_energy(hydrogen)
    assert d.last_internal_energy() > d.last_energy()
    assert d.last_entropy() > 0
    assert d.last_electron_count() == pytest.approx(2)
    assert all(0 < n < 2 for n in d.last_occupations())
    with pytest.raises(ValueError, match="shell-resolved spin"):
        d.set_spin(shell_resolved=True)
    d.set_max_iter(1)
    hydrogen["atoms"]["atomic_number"] = np.array([6, 8], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        d.calc_energy(hydrogen)
    assert len(d.last_occupations()) == len(d.last_charges()) == 0
    assert d.last_entropy() == 0
    assert np.isnan([d.last_energy(), d.last_internal_energy()]).all()


@pytest.mark.parametrize("charge", [-2, 2])
def test_saturated_fermi_spectrum(hydrogen, charge):
    d = _cluster(charge=charge, electronic_temperature=5000)
    assert np.isfinite(d.calc_forces(hydrogen)).all()
    assert d.last_occupations().tolist() == [1 - charge / 2] * 2
    assert d.last_entropy() == 0
    assert d.last_internal_energy() == d.last_energy()


def test_thermal_electronic_energy_excludes_d3(hydrogen):
    d = _cluster(electronic_temperature=3000)
    d.calc_energy(hydrogen)
    electronic = d.last_internal_energy() - d.last_e_rep()
    d.set_dispersion(atv.semiempirical.DftbD3())
    d.calc_energy(hydrogen)
    assert d.last_e_disp() != 0
    assert d.last_internal_energy() - d.last_e_rep() - d.last_e_disp() == pytest.approx(electronic, abs=1e-12)


def test_d3_options():
    d = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    assert d.dispersion is None
    d3 = atv.semiempirical.DftbD3()
    assert not d3.three_body and not d3.periodic
    assert (d3.s6, d3.s8, d3.a1, d3.a2) == (1, 0.5883, 0.5719, 3.6017)
    d.set_dispersion(atv.semiempirical.DftbD3(three_body=True, cutoff=20.0, s6=0, s8=1, a1=2, a2=3))
    d3 = d.dispersion
    assert d3.three_body
    assert (d3.cutoff, d3.s6, d3.s8, d3.a1, d3.a2) == (20, 0, 1, 2, 3)
    with pytest.raises(ValueError, match="D3 cutoff"):
        d.set_dispersion(atv.semiempirical.DftbD3(cutoff=0))
    d.set_dispersion(None)
    assert d.dispersion is None


# DFTB+ 26.1, mio-1-1 C(s,p), neutral restricted SCC, no dispersion,
# max 300 iterations, tolerance 1e-9 e, Ewald 1e-11, Fermi 3000 K
# (kBT in Ha), IndependentKFilling=No. Distorted AB graphite below.
# Concatenated per mesh in this order: detailed.out Total energy, results.tag
# mermin_energy, gross_atomic_charges, forces, stress and filling. Conversion
# factors: 27.211386245988 eV/Ha and 1.8897261245650618 bohr/angstrom.
_MESHES = [
    ((1, 1, 1), True, [1]),
    ((3, 1, 1), True, [2, 1]),
    ((3, 1, 1), False, [1] * 3),
    ((2, 2, 2), True, [1] * 4),
    ((2, 2, 2), False, [1] * 8),
]


@pytest.fixture
def graphite():
    cell = np.array([[2.46, 0, 0], [-1.23, 1.23 * np.sqrt(3), 0], [0, 0, 6.70]])
    basis = np.array([[0, 0, 0], [1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    xyz = np.vstack([np.add(basis, [i, j, 0]) for i in range(3) for j in range(3)]) @ cell
    xyz += 0.011 * np.sin(np.outer(np.arange(1, 37), [1.3, 2.1, 3.7]))
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.full(36, 6, dtype=np.uint32),
                **dict(zip("xyz", xyz.T.copy(), strict=True)),
            }
        }
    )
    frame.box = molpy.Box(molpy.core.Cell.matrix((cell.T * [3, 3, 1]).tolist()))
    frame.meta["units_style"] = "electronic"
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=3000)
    method.set_convergence(1e-9)
    method.set_max_iter(300)
    method.set_ewald(12.0, 1e-11)
    return method, frame


@pytest.fixture(params=range(len(_MESHES)), ids=["gamma", "folded3", "full3", "folded8", "full8"])
def thermal_cell(request, graphite):
    method, frame = graphite
    mesh, fold, weights = _MESHES[request.param]
    method.set_k_points(atv.semiempirical.MonkhorstPack(mesh, time_reversal=fold))
    data = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dftb2_fermi_periodic.npy")
    sizes = [155 + 144 * len(w) for _, _, w in _MESHES]
    row = np.split(data, np.cumsum(sizes)[:-1])[request.param]
    return method, frame, np.array(weights) / sum(weights), row


def test_calc_energy_periodic_fermi(thermal_cell):
    method, frame, weights, row = thermal_cell
    result = method.calc_energy(frame)
    assert result.converged
    np.testing.assert_allclose(
        [method.last_internal_energy(), method.last_energy(), frame.meta["energy"], result.energy_ha * 27.211386245988],
        row[[0, 1, 1, 1]],
        atol=1e-5,
        rtol=0,
    )
    ts = 3000 * (1.380649e-23 / 1.602176634e-19) * method.last_entropy()
    assert method.last_internal_energy() - method.last_energy() == pytest.approx(ts, abs=1e-12)
    np.testing.assert_allclose(method.last_charges(), row[2:38], atol=1e-5, rtol=0)
    occ = method.last_occupations()
    np.testing.assert_allclose(occ, row[155:], atol=1e-5, rtol=0)
    per_k = occ.reshape(-1, 144).sum(axis=1)
    assert weights @ per_k == pytest.approx(144, abs=1e-9)
    assert method.last_electron_count() == pytest.approx(144, abs=1e-9)
    if len(weights) == 2:
        assert np.max(abs(per_k - 144)) > 1e-3


def test_calc_forces_periodic_fermi(thermal_cell):
    method, frame, _, row = thermal_cell
    np.testing.assert_allclose(method.calc_forces(frame), row[38:146].reshape(36, 3), atol=1e-4, rtol=0)
    assert frame.meta["energy"] == pytest.approx(row[1], abs=1e-5)


def test_calc_stress_periodic_fermi(thermal_cell):
    method, frame, _, row = thermal_cell
    stress = np.array(method.calc_stress(frame))
    np.testing.assert_allclose(stress[[0, 3, 4, 3, 1, 5, 4, 5, 2]], row[146:155], atol=1e-5, rtol=0)
    assert frame.meta["energy"] == pytest.approx(row[1], abs=1e-5)


def test_set_k_points_invalidates_thermal_stress_and_scc(graphite):
    method, frame = graphite
    stress = method.calc_stress(frame)
    method.set_k_points(method.k_points)
    np.testing.assert_array_equal(method.last_stress(), stress)
    assert method.last_scc_iterations() > 0
    assert method.last_scc_residual() > 0
    assert len(method.last_mulliken_spin()) == 36

    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    np.testing.assert_array_equal(method.last_stress(), np.zeros(6))
    assert method.last_scc_iterations() == method.last_scc_residual() == 0
    assert len(method.last_occupations()) == len(method.last_charges()) == len(method.last_mulliken_spin()) == 0
    assert not method.last_electron_count() and not method.last_entropy()
    assert np.isnan([method.last_energy(), method.last_internal_energy()]).all()


def test_thermal_mesh_changes_and_failure(graphite):
    method, frame = graphite
    energies = []
    for i in (0, 1, 2, 3, 4, 0):
        mesh, fold, weights = _MESHES[i]
        method.set_k_points(atv.semiempirical.MonkhorstPack(mesh, time_reversal=fold))
        assert len(method.last_occupations()) == 0
        method.calc_energy(frame)
        assert len(method.last_occupations()) == len(weights) * 144
        energies.append(method.last_energy())
    np.testing.assert_allclose(
        [energies[0], energies[1], energies[3]], [energies[5], energies[2], energies[4]], atol=1e-9, rtol=0
    )
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        method.calc_energy(frame)
    assert not method.last_electron_count() and not method.last_entropy()
    assert len(method.last_occupations()) == len(method.last_charges()) == 0
    assert np.isnan([method.last_energy(), method.last_internal_energy()]).all()
