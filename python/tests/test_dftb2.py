"""DFTB2 k mesh validation and periodic result layout."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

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


@pytest.mark.parametrize("sk", ["mio", "threeob"])
def test_cluster_evaluate_requires_full_coverage(hydrogen, sk):
    se = atv.semiempirical
    method = se.DFTB2(getattr(se.DftbSkSet, sk), boundary=se.DftbBoundary.cluster)
    hydrogen.meta["units_style"] = "metal"
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    with pytest.raises(RuntimeError, match="no neighbor list"):
        driver.run(hydrogen)
    driver.set_neighbor(atv.neighbor.NeighborList(0.5, 0.1))
    with pytest.raises((ValueError, RuntimeError), match="full NeighborList"):
        driver.run(hydrogen)
    assert method.last_charges().size == 0
    driver.set_neighbor(atv.neighbor.NeighborList(1.0, 0.1))
    driver.run(hydrogen)
    assert hydrogen.meta["energy"] == method.last_energy()
    assert method.last_charges().shape == (2,)
    assert hydrogen["atoms"]["fx"][0] != 0.0


def test_dftb2_identifies_cpu_evaluators():
    se = atv.semiempirical
    for sk in (se.DftbSkSet.mio, se.DftbSkSet.threeob):
        assert isinstance(se.DFTB2(sk), se.DFTB2)
        assert isinstance(se.DFTB2(sk, se.DftbBoundary.cluster), se.DFTB2)
    assert not isinstance(se.DFTB0(), se.DFTB2)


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
    assert method.last_electron_count() > 0
    assert not method.last_occupations().size
    np.testing.assert_array_equal(stress, method.last_stress())


def test_hubbard_stress_requires_lattice(hydrogen):
    u = [0.0] * 96
    u[1] = 1.0
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    method.set_spin(u_eff=u)
    stress = np.asarray(method.calc_stress(hydrogen))
    assert stress.shape == (6,)
    np.testing.assert_array_equal(method.last_stress(), stress)
    np.testing.assert_allclose(hydrogen.meta["stress"], stress * hydrogen.box.volume(), rtol=1e-12)
    cluster = _cluster()
    cluster.set_spin(u_eff=u)
    with pytest.raises(RuntimeError, match="lattice"):
        cluster.calc_stress(hydrogen)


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


@pytest.mark.parametrize("shell_resolved", [False, True])
@pytest.mark.parametrize("sk_set", [atv.semiempirical.DftbSkSet.mio, atv.semiempirical.DftbSkSet.threeob])
def test_thermal_spin_channels(hydrogen, shell_resolved, sk_set):
    d = atv.semiempirical.DFTB2(
        sk_set=sk_set,
        boundary=atv.semiempirical.DftbBoundary.cluster,
        charge=1,
        multiplicity=2,
        electronic_temperature=20000,
    )
    with pytest.raises(ValueError, match="spin constants"):
        d.calc_forces(hydrogen)
    d.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa, shell_resolved=shell_resolved)
    forces = d.calc_forces(hydrogen)
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    assert d.last_internal_energy() > d.last_energy()
    assert d.last_entropy() > 0
    alpha, beta = d.last_occupations().reshape(2, 2)
    assert np.all((alpha > 0) & (alpha < 1))
    assert not beta.any()
    assert d.last_electron_count() == pytest.approx(1)
    hydrogen["atoms"]["atomic_number"] = np.array([6, 1], dtype=np.uint32)
    with pytest.raises(RuntimeError, match="multiplicity"):
        d.calc_forces(hydrogen)
    assert not d.last_occupations().size and not d.last_charges().size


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


def test_d4_options(hydrogen):
    se = atv.semiempirical
    method = _cluster()
    method.set_dispersion(se.DftbD3(periodic=True))
    method.set_dispersion(se.DftbD4(three_body=True, s6=0.9, s8=1.1, a1=0.5, a2=4.3))
    params = method.dispersion
    assert isinstance(params, se.DftbD4) and params.three_body
    assert (params.s6, params.s8, params.a1, params.a2) == (0.9, 1.1, 0.5, 4.3)
    assert method.calc_forces(hydrogen).shape == (2, 3)
    assert method.last_e_disp() < 0
    with pytest.raises(ValueError, match="finite"):
        method.set_dispersion(se.DftbD4(a2=np.nan))
    assert isinstance(method.dispersion, se.DftbD4)
    method.set_dispersion(se.DftbD3())
    assert isinstance(method.dispersion, se.DftbD3)
    method.set_dispersion(se.DftbD4())
    method.set_dispersion(None)
    assert method.dispersion is None
    with pytest.raises(ValueError, match="cluster"):
        se.DFTB2(se.DftbSkSet.mio).set_dispersion(se.DftbD4())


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


def test_periodic_fermi_results(hydrogen):
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=3000)
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    result = method.calc_energy(hydrogen)
    assert result.converged and method.electronic_temperature == 3000
    assert result.energy_ha * 27.211386245988 == pytest.approx(hydrogen.meta["energy"], abs=1e-12)
    assert method.last_electron_count() == pytest.approx(2, abs=1e-9)
    assert method.last_occupations().shape == (4,)
    assert method.last_charges().shape == (2,)
    assert method.calc_forces(hydrogen).shape == (2, 3)
    assert len(method.calc_stress(hydrogen)) == 6


def test_set_k_points_invalidates_thermal_stress_and_scc(hydrogen):
    frame = hydrogen
    frame["atoms"]["atomic_number"] = np.array([6, 8], dtype=np.uint32)
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=3000)
    stress = method.calc_stress(frame)
    method.set_k_points(method.k_points)
    np.testing.assert_array_equal(method.last_stress(), stress)
    assert method.last_scc_iterations() > 0
    assert method.last_scc_residual() > 0
    assert len(method.last_mulliken_spin()) == 2

    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    np.testing.assert_array_equal(method.last_stress(), np.zeros(6))
    assert method.last_scc_iterations() == method.last_scc_residual() == 0
    assert len(method.last_occupations()) == len(method.last_charges()) == len(method.last_mulliken_spin()) == 0
    assert not method.last_electron_count() and not method.last_entropy()
    assert np.isnan([method.last_energy(), method.last_internal_energy()]).all()


def test_periodic_fermi_failed_solve(hydrogen):
    frame = hydrogen
    frame["atoms"]["atomic_number"] = np.array([6, 8], dtype=np.uint32)
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=3000)
    method.calc_energy(frame)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        method.calc_energy(frame)
    assert not method.last_electron_count() and not method.last_entropy()
    assert len(method.last_occupations()) == len(method.last_charges()) == 0
    assert np.isnan([method.last_energy(), method.last_internal_energy()]).all()
    with pytest.raises(RuntimeError, match="periodic calc_energy"):
        method.bands([[0, 0, 0]])


def _periodic_water(cell, xyz, cutoff, mode):
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
                **{a: v.copy() for a, v in zip("xyz", xyz.T, strict=True)},
            }
        }
    )
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    frame.meta["units_style"] = "electronic"
    se = atv.semiempirical
    d = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.lattice)
    d.set_convergence(1e-10)
    d.set_mixing(0.3)
    d.set_max_iter(200)
    d.set_ewald(10.0, 1e-11)
    if mode != "off":
        d.set_dispersion(se.DftbD3(periodic=True, three_body=mode == "atm", cutoff=cutoff / 1.8897261245650618))
    d.calc_energy(frame)
    energy = d.last_energy()
    dispersion = d.last_e_disp()
    charges = d.last_charges().copy()
    forces = d.calc_forces(frame)
    stress = np.asarray(d.calc_stress(frame))
    np.testing.assert_allclose(frame.meta["stress"], stress * frame.box.volume(), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(d.last_charges(), charges)
    np.testing.assert_array_equal(np.column_stack([frame["atoms"][a] for a in "xyz"]), xyz)
    tensor = stress[[0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(3, 3)
    return energy, charges, forces, tensor, dispersion


# DFTB+ 26.1 / simple-dftd3 1.7.0, mio-1-1, Gamma, 0 K, neutral singlet.
# SCC 1e-10, Anderson 0.3 (6 generations), Ewald 1e-11. DftD3 with
# BeckeJohnson (1, 0.5883, 0.5719, 3.6017), Cutoff = CutoffCN = 22 Bohr.
# results.tag energy, gross charges, forces, stress converted to eV, e, Å.
_SKEW = np.array([[5.1, 0.77, -0.36], [0, 5.45, 0.53], [0, 0, 5.8]])
_WATER = np.array([[1.64, 1.71, 1.5], [2.41, 1.77, 2.07], [0.90, 1.62, 2.11]])


def test_triclinic_d3_reference():
    off, bj, atm = [_periodic_water(_SKEW, _WATER, 22, mode) for mode in ("off", "bj", "atm")]
    # Store the two increments separately so an error in the small three-body term is visible.
    base, pair, triple = np.array(
        [
            [
                -110.96601195247183,
                -0.592781858656847,
                0.296728010191407,
                0.296053848465438,
                -0.1510017571831112,
                -0.014410841676581833,
                -0.09942693471450402,
                0.43802603749178365,
                0.050369192321418066,
                0.09666955009969155,
                -0.2870242803086735,
                -0.035958350644836184,
                0.0027573846148121225,
                0.004353491552583022,
                0.0003231005194504776,
                0.0004799934963951954,
                0.0003231004615402654,
                -0.00018566243085891694,
                0.000005811737828858105,
                0.00047999346251012336,
                0.000005811729791355243,
                -0.00016588618879257076,
            ],
            [
                -0.017884310277040072,
                0,
                0,
                0,
                -0.000020198052771008834,
                -0.000011158216692253378,
                -0.00022440940769972995,
                0.0013926153815720377,
                0.00002268526723752523,
                0.0001051400847165429,
                -0.0013724173288009456,
                -0.00001152705054525971,
                0.0001192693229826753,
                -0.00009957966570733803,
                -1.0557688177490702e-7,
                3.194016120822759e-7,
                -1.0557688177490702e-7,
                -0.000050005739944603575,
                -0.00000176890208630568,
                3.194016120823301e-7,
                -0.0000017689020863056606,
                -0.00004085437700425957,
            ],
            [
                0.00007058908700230404,
                0,
                0,
                0,
                0.00001950832911321032,
                -0.0000029042795333233257,
                -0.00005819542955343149,
                -0.000018314482109982322,
                0.000010488777573106067,
                0.000022726552180746262,
                -0.000001193847003366777,
                -0.0000075844980397463124,
                0.00003546887737249701,
                0.0000020019387757305024,
                -1.8236465673291628e-7,
                -1.957624788604664e-7,
                -1.8236465673280786e-7,
                1.9034570357821432e-7,
                -8.870933933938132e-8,
                -1.957624788604664e-7,
                -8.870933933938216e-8,
                0.0000016942788145995287,
            ],
        ]
    )
    for result, ref in zip((off, bj, atm), (base, base + pair, base + pair + triple), strict=True):
        energy, charges, forces, stress, dispersion = result
        np.testing.assert_allclose(energy, ref[0], atol=1e-5, rtol=0)
        np.testing.assert_allclose(charges, ref[1:4], atol=1e-5, rtol=0)
        np.testing.assert_allclose(forces, ref[4:13].reshape(3, 3), atol=1e-4, rtol=0)
        np.testing.assert_allclose(stress, ref[13:].reshape(3, 3).T, atol=1e-5, rtol=0)
        np.testing.assert_allclose(dispersion, ref[0] - base[0], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(charges, off[1])
    for high, low, ref in ((bj, off, pair), (atm, bj, triple)):
        np.testing.assert_allclose(high[0] - low[0], ref[0], atol=1e-7, rtol=0)
        np.testing.assert_allclose(high[2] - low[2], ref[4:13].reshape(3, 3), atol=1e-6, rtol=0)
        np.testing.assert_allclose(high[3] - low[3], ref[13:].reshape(3, 3).T, atol=1e-8, rtol=0)


def test_periodic_d3_cutoffs():
    # Same deck with CutoffCN capped at 40 Bohr.
    bj = _periodic_water(_SKEW, _WATER, 43, "bj")[-1]
    atm = _periodic_water(_SKEW, _WATER, 43, "atm")[-1]
    np.testing.assert_allclose([bj, atm - bj], [-0.018095306741486183, 0.000073349264710032], atol=1e-7, rtol=0)


@needs("ATV_BUILD_POTENTIALS")
def test_mounted_periodic_d3_neighbor_reach_in_nanometers(hydrogen):
    hydrogen.meta["units_style"] = "nano"
    hydrogen["atoms"]["x"][1] = 0.08
    hydrogen.box = molpy.Box(molpy.core.Cell.matrix([[0.51, 0.07, 0], [0, 0.54, 0.02], [0, 0, 0.58]]))
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    method.set_dispersion(atv.semiempirical.DftbD3(periodic=True, three_body=True, cutoff=6.0))
    method.calc_energy(hydrogen)
    expected = method.last_e_disp()
    driver = atv.Evaluate(units="nano").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(0.61, 0.03))
    driver.run(hydrogen)
    np.testing.assert_allclose(method.last_e_disp(), expected, atol=1e-10, rtol=0)


@needs("ATV_BUILD_POTENTIALS")
@pytest.mark.parametrize("delta", [-2.0, 2.0])
def test_combined_3ob_and_d3_cutoff_in_nanometers(hydrogen, delta):
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice)
    lattice = method.neighbor_cutoff
    method.set_dispersion(se.DftbD3(periodic=True, cutoff=lattice + delta))
    reach = max(lattice, lattice + delta)
    assert method.neighbor_cutoff == reach
    method.calc_energy(hydrogen)
    expected = method.last_energy()
    frame = atv.units.convert(hydrogen, "nano")
    short = atv.Evaluate(units="nano").set_neighbor(atv.neighbor.NeighborList(0.1 * (reach - 1), 0.2))
    with pytest.raises(RuntimeError, match="cutoff"):
        short.set_evaluator(method).run(frame)
    driver = atv.Evaluate(units="nano").set_neighbor(atv.neighbor.NeighborList(0.1 * reach + 0.01, 0.03))
    driver.set_evaluator(method).run(frame)
    result = atv.units.convert(frame, "electronic")
    np.testing.assert_allclose(result.meta["energy"], expected, atol=1e-10, rtol=0)


def test_bands_use_converged_snapshot_and_frame_units(hydrogen):
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, electronic_temperature=300)
    path = np.array([[0, 0, 0], [0.17, 0, 0]])
    with pytest.raises(RuntimeError, match="periodic calc_energy"):
        method.bands(path)
    with pytest.raises(RuntimeError, match="periodic calc_energy"):
        _cluster().bands(path)
    method.calc_energy(hydrogen)
    ev = method.bands(path)
    assert ev.shape == (2, 2)
    method.calc_energy(atv.units.convert(hydrogen, "electron"))
    np.testing.assert_allclose(method.bands(path) * 27.211386245988, ev, rtol=1e-10)
    method.calc_energy(hydrogen)
    charges = method.last_charges()
    occupations = method.last_occupations()
    energy = method.last_energy()
    hydrogen["atoms"]["x"][1] = 1.1
    np.testing.assert_array_equal(method.bands(path[::-1].tolist()), ev[::-1])
    np.testing.assert_array_equal(method.last_charges(), charges)
    np.testing.assert_array_equal(method.last_occupations(), occupations)
    assert method.last_energy() == energy
    with pytest.raises(TypeError):
        method.bands([[0, 0]])
    with pytest.raises(ValueError, match="nonempty"):
        method.bands([])
    with pytest.raises(ValueError, match="finite"):
        method.bands([[np.nan, 0, 0]])
    method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
    with pytest.raises(RuntimeError, match="periodic calc_energy"):
        method.bands(path)


def test_thermal_hubbard_correction(hydrogen):
    method = _cluster(electronic_temperature=20000)
    method.set_hubbard_correction({1: ("s", 2.0)})
    assert method.electronic_temperature == 20000
    assert method.calc_forces(hydrogen).shape == (2, 3)
    assert method.last_energy() == hydrogen.meta["energy"]
    assert method.last_e_u() > 0
    assert method.last_entropy() > 0
    assert len(method.last_shell_populations()) == len(method.last_occupations()) == 2
    with pytest.raises(ValueError, match="FLL"):
        _cluster(multiplicity=3, electronic_temperature=20000).set_hubbard_correction({1: ("s", 2.0)})


def test_hubbard_correction_blocks(hydrogen):
    method = _cluster()
    hydrogen["atoms"]["atomic_number"] = np.array([7, 7], dtype=np.uint32)
    hydrogen["atoms"]["x"] = np.array([0.0, 1.11])
    hydrogen.meta["units_style"] = "metal"
    for block in ("p", "sp"):
        method.set_hubbard_correction({7: (block, 2.0)})
        assert method.hubbard_correction == {7: (block, 2.0)}
        assert not method.last_shell_populations()
        forces = method.calc_forces(hydrogen)
        assert len(method.last_shell_populations()) == 4
        assert method.last_energy() == hydrogen.meta["energy"]
        assert np.isfinite(method.last_e_u())
        np.testing.assert_array_equal(method.last_charges(), hydrogen["atoms"]["charge"])
        np.testing.assert_array_equal(forces, np.column_stack([hydrogen["atoms"][key] for key in ("fx", "fy", "fz")]))
    for invalid in ({1: ("p", 1.0)}, {7: ("d", 1.0)}, {7: ("s", -1.0)}, {7: ("sp", np.nan)}):
        with pytest.raises(ValueError, match="FLL"):
            method.set_hubbard_correction(invalid)
    assert method.hubbard_correction == {7: ("sp", 2.0)}
    method.set_hubbard_correction({})
    assert not method.last_shell_populations()
    assert not len(method.last_charges())
    hydrogen["atoms"]["atomic_number"] = np.array([7, 15], dtype=np.uint32)
    method.set_hubbard_correction({7: ("p", 2.0)})
    with pytest.raises(ValueError, match="FLL"):
        method.calc_energy(hydrogen)


@pytest.fixture
def co(hydrogen):
    hydrogen["atoms"]["atomic_number"] = np.array([6, 8], dtype=np.uint32)
    hydrogen["atoms"]["x"] = np.array([0.0, 1.14])
    hydrogen.meta["units_style"] = "metal"
    return hydrogen


def test_shell_scc_populations_and_toggle(co):
    method = _cluster()
    assert not method.shell_resolved_scc
    method.set_shell_resolved_scc(True)
    assert method.shell_resolved_scc
    with pytest.raises(AttributeError):
        method.shell_resolved_scc = False
    forces = method.calc_forces(co)
    assert len(method.last_shell_populations()) == 4
    assert method.last_energy() == co.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), co["atoms"]["charge"])
    np.testing.assert_array_equal(forces, np.column_stack([co["atoms"][key] for key in ("fx", "fy", "fz")]))
    with pytest.raises(ValueError, match="atomic SCC"):
        method.td_casida(co, 1)
    method.set_shell_resolved_scc(False)
    assert not method.last_shell_populations()
    assert not len(method.last_charges())


@needs("ATV_BUILD_POTENTIALS")
def test_shell_scc_rejects_short_molecular_list(co):
    method = _cluster()
    method.set_shell_resolved_scc(True)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(0.5, 0.1))
    with pytest.raises(ValueError, match="full NeighborList cutoff"):
        driver.set_evaluator(method).run(co)


def test_shell_scc_requires_mio_cluster():
    se = atv.semiempirical
    for model in (se.DFTB2(se.DftbSkSet.mio), se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster)):
        with pytest.raises(ValueError, match="mio cluster"):
            model.set_shell_resolved_scc(True)


def test_electric_field(hydrogen):
    method = _cluster()
    field = (0.1, -0.02, 0.03)  # V/Å
    method.set_electric_field(field)
    np.testing.assert_array_equal(method.electric_field, field)
    forces = method.calc_forces(hydrogen)
    np.testing.assert_array_equal(forces, np.column_stack([hydrogen["atoms"][k] for k in ("fx", "fy", "fz")]))
    np.testing.assert_array_equal(method.last_charges(), hydrogen["atoms"]["charge"])
    assert method.last_energy() == hydrogen.meta["energy"]
    with pytest.raises(ValueError, match="finite"):
        method.set_electric_field((0, np.nan, 0))
    with pytest.raises(TypeError):
        method.set_electric_field((0, 1))
    np.testing.assert_array_equal(method.electric_field, field)
    method.set_electric_field((0, 0, 0))
    assert len(method.last_charges()) == 0
    lattice = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    with pytest.raises(ValueError, match="cluster"):
        lattice.set_electric_field(field)


def test_external_potential_owns_rows_and_preserves_valid_results(hydrogen):
    method = _cluster()
    assert method.external_potential is None and method.external_potential_gradient is None
    potential = np.array([-0.25, 0.125])
    gradient = np.array([[0.5, -0.25, 0.125], [0.0, 0.0, 0.25]])
    method.set_external_potential(potential, gradient=gradient)
    forces = method.calc_forces(hydrogen)
    energy = method.last_energy()
    potential[:] = 0
    gradient[:] = 0
    method.external_potential[0] = 1
    method.external_potential_gradient[0][0] = 2
    with pytest.raises(AttributeError):
        method.external_potential = None
    with pytest.raises(AttributeError):
        method.external_potential_gradient = None
    for v, g in [
        ([], None),
        (None, gradient),
        (potential, []),
        (potential, gradient[:1]),
        ([0, np.inf], None),
        (potential, [[0, 0, 0], [0, np.nan, 0]]),
    ]:
        with pytest.raises(ValueError, match="external potential"):
            method.set_external_potential(v, g)
    with pytest.raises(TypeError):
        method.set_external_potential(potential, [[1, 2], [3, 4]])
    np.testing.assert_array_equal(method.external_potential, [-0.25, 0.125])
    np.testing.assert_array_equal(method.external_potential_gradient, [[0.5, -0.25, 0.125], [0.0, 0.0, 0.25]])
    assert method.last_energy() == energy
    real = atv.units.convert(hydrogen, "real")
    kcal = 23.060547830619  # kcal/mol per eV
    np.testing.assert_allclose(method.calc_forces(real), forces * kcal, rtol=1e-9, atol=1e-10)
    assert method.last_energy() == pytest.approx(energy * kcal, rel=1e-9)


def test_external_potential_energy_only_and_retry(hydrogen):
    method = _cluster()
    v = [0.0, 0.0]
    g = np.zeros((2, 3))
    method.set_external_potential(v, g)
    method.calc_forces(hydrogen)
    method.set_external_potential(v)
    assert method.external_potential_gradient is None
    assert np.isnan(method.last_energy())
    method.calc_energy(hydrogen)
    energy = method.last_energy()
    hydrogen["atoms"]["fx"] = np.full(2, 7.0)
    with pytest.raises(ValueError, match="gradient"):
        method.calc_forces(hydrogen)
    assert np.isnan(method.last_energy()) and not method.last_charges().size
    assert hydrogen.meta["energy"] == energy
    np.testing.assert_array_equal(hydrogen["atoms"]["fx"], [7.0, 7.0])
    method.set_external_potential(v, g)
    assert method.calc_forces(hydrogen).shape == (2, 3)
    method.set_external_potential(None)
    assert method.external_potential is None and method.external_potential_gradient is None
    assert np.isnan(method.last_energy())


def test_external_potential_mounted_retry(hydrogen):
    hydrogen.meta["units_style"] = "metal"
    hydrogen.meta["energy"] = 23.0
    hydrogen["atoms"]["fx"] = np.full(2, 13.0)
    method = _cluster()
    v = [-0.1, 0.2]
    method.set_external_potential(v)
    driver = atv.Evaluate(units="metal").set_evaluator(method)
    driver.set_neighbor(atv.neighbor.NeighborList(1.0, 0.1))
    with pytest.raises(ValueError, match="gradient"):
        driver.run(hydrogen)
    assert hydrogen.meta["energy"] == 23.0
    np.testing.assert_array_equal(hydrogen["atoms"]["fx"], [13.0, 13.0])
    method.set_external_potential(v, np.zeros((2, 3)))
    driver.run(hydrogen)
    assert hydrogen.meta["energy"] == method.last_energy()
    assert not np.any(hydrogen["atoms"]["fx"] == 13.0)


def test_external_potential_incompatible_options(hydrogen):
    v = [0.0, 0.0]
    with pytest.raises(ValueError, match="cluster"):
        atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio).set_external_potential(v)
    method = _cluster()
    method.set_external_potential(v)
    with pytest.raises(ValueError, match="LC-DFTB"):
        method.set_range_separation(0.3)
    assert method.external_potential == v
    method.set_external_potential(None)
    method.set_range_separation(0.3)
    with pytest.raises(ValueError, match="LC-DFTB"):
        method.set_external_potential(v)
    method.set_range_separation(None)
    u = [0.0] * 96
    u[1] = 1.0
    method.set_spin(u_eff=u)
    method.set_external_potential(v, np.zeros((2, 3)))
    method.calc_energy(hydrogen)
    with pytest.raises(ValueError, match="u_eff"):
        method.calc_forces(hydrogen)


def test_mio_phosphine_sulfide():
    xyz = np.array([[0, 0, 0], [0.12, -0.08, 1.94], [1.31, 0.03, -0.53], [-0.62, 1.18, -0.44], [-0.71, -1.11, -0.48]])
    atoms = dict(zip("xyz", xyz.T.copy(), strict=True))
    atoms["atomic_number"] = np.array([15, 16, 1, 1, 1], dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "metal"
    method = _cluster()
    forces = method.calc_forces(frame)
    assert forces.shape == (5, 3)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")]))
    method.set_shell_resolved_scc(True)
    with pytest.raises(ValueError, match="atomic SCC"):
        method.calc_forces(frame)
    se = atv.semiempirical
    with pytest.raises(ValueError, match="boundary=cluster"):
        se.DFTB2(se.DftbSkSet.mio).calc_forces(frame)


def test_hubbard_mesh_forces_and_stress(hydrogen):
    se = atv.semiempirical
    method = se.DFTB2(se.DftbSkSet.mio)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    u = [0.0] * 96
    u[1] = 2.0
    method.set_spin(u_eff=u)
    assert method.calc_forces(hydrogen).shape == (2, 3)
    assert method.last_charges().shape == (2,)
    assert method.last_energy() == hydrogen.meta["energy"]
    assert method.last_e_u() > 0
    stress = np.asarray(method.calc_stress(hydrogen))
    assert stress.shape == (6,)
    np.testing.assert_array_equal(method.last_stress(), stress)
    np.testing.assert_allclose(hydrogen.meta["stress"], stress * hydrogen.box.volume(), rtol=1e-12)
    assert method.last_e_u() > 0
    method.set_k_points(se.MonkhorstPack((2, 1, 1)))
    assert len(method.last_charges()) == 0
    assert np.isnan(method.last_e_u())
    method.calc_energy(hydrogen)
    method.set_spin()
    assert np.isnan(method.last_e_u())
    assert np.isnan(method.last_energy())


def test_point_charges_follow_geometry_and_frame_units(hydrogen):
    method = _cluster()
    positions = np.array([[2.0, 0.5, -0.25]])
    charges = np.array([-0.25])
    method.set_point_charges(positions, charges)
    positions[0, 0] += 0.5
    charges[0] = 0.25
    assert method.point_charge_positions == [[2.0, 0.5, -0.25]]
    assert method.point_charges == [-0.25]
    assert method.calc_forces(hydrogen).shape == (2, 3)
    energy = method.last_energy()
    forces = np.array(method.last_point_charge_forces())
    assert forces.shape == (1, 3)
    method.calc_forces(atv.units.convert(hydrogen, "real"))
    np.testing.assert_allclose(method.last_point_charge_forces(), forces * 23.060547830619, rtol=1e-9, atol=1e-10)
    method.set_point_charges(positions, [-0.25])
    assert not method.last_point_charge_forces()
    method.calc_forces(hydrogen)
    assert method.last_energy() != energy
    method.calc_energy(hydrogen)
    assert not method.last_point_charge_forces()
    method.set_point_charges([], [])
    assert not method.point_charges


def test_point_charges_reject_invalid_input(hydrogen):
    method = _cluster()
    site = [[2.0, 0.5, -0.25]]
    method.set_point_charges(site, [0.5])
    method.calc_forces(hydrogen)
    forces = method.last_point_charge_forces()
    with pytest.raises(TypeError):
        method.set_point_charges([[1, 2]], [0.1])
    for positions, charges in [(site, []), (site * 2, [1, -1]), ([[np.nan, 0, 1]], [1]), (site, [np.inf])]:
        with pytest.raises(ValueError, match="point charge"):
            method.set_point_charges(positions, charges)
    assert method.last_point_charge_forces() == forces
    hydrogen["atoms"]["x"][0] = 2.0
    hydrogen["atoms"]["y"][0] = 0.5
    hydrogen["atoms"]["z"][0] = -0.25
    with pytest.raises(ValueError, match="coincides"):
        method.calc_forces(hydrogen)
    assert not method.last_point_charge_forces()
    with pytest.raises(ValueError, match="cluster"):
        atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio).set_point_charges(site, [0.1])


@pytest.mark.parametrize(
    "positions, charges",
    [
        (np.array([[1 + 2j, 0, 0]]), [-0.5]),
        ([[1, 0, 0]], np.array([-0.5 + 2j])),
        ([[1, np.complex64(complex(0, np.nan)), 0]], [-0.5]),
        ([[1, 0, 0]], [np.complex128(complex(-0.5, np.inf))]),
    ],
)
def test_point_charges_reject_complex_input(positions, charges):
    method = _cluster()
    method.set_point_charges(np.array([[2, 0, 0]]), np.array([0.5], dtype=np.float32))
    with pytest.raises((TypeError, ValueError)):
        method.set_point_charges(positions, charges)
    assert method.point_charge_positions == [[2, 0, 0]]
    assert method.point_charges == [0.5]


@pytest.mark.parametrize(
    "positions, charges",
    [
        (np.ma.array([[1.0, 2.0, 3.0]], mask=[[False, True, False]]), [-0.5]),
        ([np.ma.array([1.0, 2.0, 3.0], mask=[True, False, False])], [-0.5]),
        ([[1, 2, 3]], np.ma.array([-9999.0], mask=[True])),
    ],
)
def test_point_charges_reject_masked_values(positions, charges):
    method = _cluster()
    method.set_point_charges(np.ma.array([[2, 0, 0]], mask=False), np.ma.array([0.5], mask=False))
    with pytest.raises((TypeError, ValueError)):
        method.set_point_charges(positions, charges)
    assert method.point_charge_positions == [[2, 0, 0]]
    assert method.point_charges == [0.5]
