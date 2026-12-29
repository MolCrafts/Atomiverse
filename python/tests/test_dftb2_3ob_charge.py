"""Restricted 3ob-3-1 molecular ions against DFTB+ 26.1 results.tag.

Nonperiodic, atomic SCC (1e-11 e, 300 steps), H(s) and C/N/O(sp), no third
order, damping or dispersion. Positions in Å below times 1.8897261245650618
for Bohr. Fermi width in Ha is T * k_B [eV/K] / 27.211386245988. The tuples
hold mermin_energy F, U = 2 * extrapolated0_energy - F (eV), gross_atomic_charges,
populations from neutral valence minus gross charge, filling and forces (eV/Å).
"""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

IONS = {
    1: (
        [7, 1, 1, 1, 1],
        [5, 1, 1, 1, 1],
        [[0, 0, 0], [0.62, 0.59, 0.58], [0.58, -0.64, -0.57], [-0.56, 0.62, -0.63], [-0.61, -0.58, 0.59]],
    ),
    -1: ([6, 8, 8, 1], [4, 6, 6, 1], [[0, 0, 0], [1.22, 0.08, 0.03], [-0.61, 1.12, -0.04], [-0.58, -0.94, 0.08]]),
}

PINS = {
    (1, 0): (
        -98.45862736435,
        -98.45862736435,
        [-0.1129265487005, 0.27815210721446, 0.27619935239167, 0.2800299988123, 0.27854509028207],
        [5.1129265487005, 0.72184789278553, 0.72380064760833, 0.7199700011877, 0.72145490971793],
        [2, 2, 2, 2, 0, 0, 0, 0],
        [
            [0.10196153670616, 0.23409999618793, -0.4997521574064],
            [-0.29110334305882, -0.28587713054763, -0.15649783733858],
            [-0.22137653969479, 0.35300705911307, 0.17817308418642],
            [0.37533754667653, -0.58032185213292, 0.53907779531232],
            [0.035180799370909, 0.27909192737956, -0.061000884753751],
        ],
    ),
    (1, 20000): (
        -98.502513208815,
        -98.188950009475,
        [-0.1108468056293, 0.27772977229542, 0.27562852912652, 0.27914180735216, 0.27834669685521],
        [5.1108468056293, 0.72227022770458, 0.72437147087348, 0.72085819264784, 0.72165330314479],
        [
            1.9999792075689,
            1.9959404219585,
            1.9956910591107,
            1.9956723698648,
            0.0051643711765945,
            0.0044646461742561,
            0.0030733967682893,
            0.000014527378019709,
        ],
        [
            [0.091598054806791, 0.20382972611547, -0.43326663601513],
            [-0.19094974291147, -0.18334257203311, -0.070911868542446],
            [-0.12175291436206, 0.23785940277427, 0.077579413360873],
            [0.26866965453517, -0.44906038540816, 0.41035579491674],
            [-0.047565052068438, 0.19071382855152, 0.016243296279959],
        ],
    ),
    (-1, 0): (
        -237.10579211118,
        -237.10579211118,
        [0.58213264663585, -0.69942467924056, -0.76194468425282, -0.12076328314247],
        [3.4178673533642, 6.6994246792406, 6.7619446842528, 1.1207632831425],
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0],
        [
            [-1.0554010619529, 4.0902860239898, 0.14392221949546],
            [5.7342781169924, -3.0327875975986, 0.095019449869878],
            [-3.8680874346368, 0.82405217418143, -0.24595946458038],
            [-0.81078962040265, -1.8815506005727, 0.0070177952150426],
        ],
    ),
    (-1, 20000): (
        -238.97111363037,
        -233.84928340559,
        [0.38070998696052, -0.62656740498868, -0.66366062290943, -0.090481959062408],
        [3.6192900130395, 6.6265674049887, 6.6636606229094, 1.0904819590624],
        [
            1.9999959204765,
            1.9999869269883,
            1.9973894188753,
            1.987371066104,
            1.980172160419,
            1.9790805135541,
            1.8763526054525,
            1.8725692151313,
            1.8244845646056,
            0.4812191368873,
            0.0013778359164111,
            6.2616689081636e-7,
            9.4228211802593e-9,
        ],
        [
            [-4.0291143098505, -0.92202946248884, -0.23896058856891],
            [10.106147446759, -2.146025857789, 0.32925928686965],
            [-5.36809549187, 4.6583355916804, -0.23745541132365],
            [-0.70893764503818, -1.5902802714025, 0.1471567130229],
        ],
    ),
}


def _frame(numbers, xyz):
    atoms = {"atomic_number": np.array(numbers, dtype=np.uint32)}
    for axis, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms[axis] = column.copy()
    frame = molpy.Frame({"atoms": atoms})
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    return frame


def _model(charge, temperature):
    se = atv.semiempirical
    d = se.DFTB2(
        se.DftbSkSet.threeob, boundary=se.DftbBoundary.cluster, charge=charge, electronic_temperature=temperature
    )
    d.set_convergence(1e-11)
    d.set_max_iter(300)
    return d


@pytest.mark.parametrize("charge, temperature", PINS)
def test_calc_energy(charge, temperature):
    numbers, valence, xyz = IONS[charge]
    frame = _frame(numbers, xyz)
    d = _model(charge, temperature)
    free, internal, gross, populations, filling, _ = PINS[charge, temperature]
    result = d.calc_energy(frame)
    assert result.converged and d.last_scc_residual() <= 1e-11
    np.testing.assert_allclose(
        [result.energy_ha * 27.211386245988, d.last_energy(), frame.meta["energy"]], free, atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(d.last_internal_energy(), internal, atol=1e-5, rtol=0)
    q = d.last_charges()
    np.testing.assert_array_equal(frame["atoms"]["charge"], q)
    np.testing.assert_allclose(q, gross, atol=1e-5, rtol=0)
    p = np.asarray(valence) - q
    np.testing.assert_allclose(p, populations, atol=1e-5, rtol=0)
    np.testing.assert_allclose(d.last_occupations(), filling, atol=1e-5, rtol=0)
    np.testing.assert_allclose(q.sum(), charge, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        [p.sum(), d.last_electron_count(), d.last_occupations().sum()], sum(valence) - charge, atol=1e-8, rtol=0
    )
    if temperature:
        assert d.last_entropy() > 0 and d.last_energy() < d.last_internal_energy()
        np.testing.assert_allclose(
            d.last_entropy() * temperature * (1.380649e-23 / 1.602176634e-19), internal - free, atol=1e-5, rtol=0
        )
    else:
        assert d.last_entropy() == 0 and d.last_energy() == d.last_internal_energy()
        np.testing.assert_array_equal(d.last_occupations(), filling)


@pytest.mark.parametrize("charge, temperature", PINS)
def test_calc_forces(charge, temperature):
    numbers, _, xyz = IONS[charge]
    frame = _frame(numbers, xyz)
    d = _model(charge, temperature)
    free, _, gross, _, _, expected = PINS[charge, temperature]
    forces = d.calc_forces(frame)
    np.testing.assert_allclose(forces, expected, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), forces)
    np.testing.assert_allclose([frame.meta["energy"], d.last_energy()], free, atol=1e-5, rtol=0)
    np.testing.assert_allclose(d.last_charges(), gross, atol=1e-5, rtol=0)


def test_thermal_reuse_after_species_change_and_bad_count():
    numbers, _, xyz = IONS[-1]
    d = _model(-1, 20000)
    # Same AO count as HCOO⁻ but two fewer electrons.
    d.calc_forces(_frame([6, 6, 8, 1], xyz))
    assert d.last_electron_count() == pytest.approx(16, abs=1e-8, rel=0)
    frame = _frame(numbers, xyz)
    d.calc_forces(frame)
    np.testing.assert_allclose(d.last_occupations(), PINS[-1, 20000][4], atol=1e-5, rtol=0)
    with pytest.raises(RuntimeError, match="electron count"):
        d.calc_forces(_frame([6, 7, 8, 1], xyz))
    assert np.isnan([d.last_energy(), d.last_internal_energy()]).all()
    assert len(d.last_occupations()) == len(d.last_charges()) == 0
    assert d.last_entropy() == 0
    np.testing.assert_allclose(d.calc_forces(frame), PINS[-1, 20000][5], atol=1e-4, rtol=0)


@pytest.mark.parametrize("temperature", [0, 20000])
@pytest.mark.parametrize("charge", [-2, 0, 2])
def test_hydrogen_filling_limits(charge, temperature):
    frame = _frame([1, 1], [[0, 0, 0], [0.74, 0, 0]])
    d = _model(charge, temperature)
    assert np.isfinite(d.calc_forces(frame)).all()
    np.testing.assert_allclose(d.last_charges(), [charge / 2] * 2, atol=1e-8, rtol=0)
    if charge:
        np.testing.assert_array_equal(d.last_occupations(), [1 - charge / 2] * 2)
        assert d.last_entropy() == 0


@pytest.mark.parametrize("charge", [-1, 1])
def test_charged_lattice_rejected(charge):
    se = atv.semiempirical
    with pytest.raises(ValueError, match="neutral lattice"):
        se.DFTB2(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, charge=charge)
