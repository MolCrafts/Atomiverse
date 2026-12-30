"""Restricted mio-1-1 on-site correction through the public Python API."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

se = atv.semiempirical
row = se.DftbOnsiteIntegral
TABLE = [
    row(1, [0], [0]),
    row(6, [0, 0.04973, 0.04973, -0.01203], [0, 0.10512, 0.10512, 0.02643]),
    row(8, [0, 0.08672, 0.08672, -0.00523], [0, 0.14969, 0.14969, 0.03834]),
]

# DFTB+ 26.1, parser 12, neutral nonperiodic mio-1-1, lmax H=s, C/O=p.
# Fermi 0 K, SCC 1e-11 e, 300 cycles, atomic gamma. Coordinates below in Å
# times 1.8897261245650618 for Bohr. Off then OnSiteCorrection with TABLE [Ha].
# results.tag extrapolated0_energy [eV], gross_atomic_charges [e], forces
# [eV/Å] using 27.211386245988 eV/Ha. Tightening SCC to 1e-12 changed
# no force by more than 3e-11 eV/Å.
WATER = ([8, 1, 1], [[0, 0, 0], [0.757, 0, 0.586], [-0.742, 0.062, 0.612]])
WATER_PINS = (
    (
        -110.95068912651008,
        [-0.587449356450755, 0.294359730745725, 0.293089625705029],
        [
            [-0.28940581674021343, 0.012698616489786811, 0.01896040073849653],
            [0.6734999903034066, -0.022172258660989663, 0.0970892238312172],
            [-0.38409417356319625, 0.009473642171202848, -0.11604962456971477],
        ],
    ),
    (
        -110.21791755150102,
        [-0.666812748699411, 0.334199104456986, 0.332613644242425],
        [
            [-0.2885197945722523, 0.03324697012748466, 0.41284511625560477],
            [0.9114160695109138, -0.04222069661226029, -0.10237076454917415],
            [-0.6228962749386601, 0.008973726484775676, -0.3104743517064302],
        ],
    ),
)
ACROLEIN = (
    [8, 6, 1, 6, 1, 6, 1, 1],
    [
        [-0.62, 1.04, 0.05],
        [0, 0, 0],
        [-0.55, -0.95, 0],
        [1.46, 0, 0],
        [1.98, 0.95, 0],
        [2.14, -1.16, 0.14],
        [3.22, -1.16, 0.21],
        [1.59, -2.09, 0.25],
    ],
)
ACROLEIN_PINS = (
    (
        -270.39466985371695,
        [
            -0.369746536138277,
            0.345689870448123,
            0.0178863833758373,
            -0.122355282581538,
            0.108911386728296,
            -0.175983430452126,
            0.101188372810191,
            0.0944092358094897,
        ],
        [
            [-0.10441224664843975, 0.050367791643875566, -0.07334534810621178],
            [-0.44586540794875007, 1.7366244845066232, 0.12761292460527965],
            [-0.25363732756245777, -1.2545787443679604, -0.05903428168860543],
            [0.8327205656980441, -1.6561319518220712, 0.29039733719975097],
            [0.20270875685886736, 0.4575245519560097, -0.1688444618851029],
            [-0.5993708052186617, 1.1860737763994984, -0.0355763084136534],
            [0.36338063050437963, -0.16502505288535493, 0.015915523686420737],
            [0.004475834317015938, -0.3548548554306169, -0.09712538539787863],
        ],
    ),
    (
        -269.27803805154116,
        [
            -0.413847375049706,
            0.422737843654245,
            -0.00644458109541945,
            -0.126684294183117,
            0.101503720725192,
            -0.160460482790516,
            0.0951654996106794,
            0.0880296691286367,
        ],
        [
            [-0.6495101466567692, 0.910481908312709, -0.0327699980433243],
            [0.154917586069227, 1.001822635206845, 0.0826941977018169],
            [-0.23842173232462696, -1.3055770353235892, -0.061073635748143486],
            [0.6963014004482078, -1.6064946396820063, 0.29937833620051413],
            [0.18562522657645056, 0.42883105572170593, -0.18048429584804046],
            [-0.5308417556674183, 1.1182288161450518, -0.01926014387860375],
            [0.34334629759402907, -0.19372758947779073, 0.01424588523311103],
            [0.038583123960897095, -0.3535651509029303, -0.10273034561732927],
        ],
    ),
)


def molecule(z, xyz):
    atoms = dict(zip("xyz", np.array(xyz, dtype=float).T.copy(), strict=True))
    atoms["atomic_number"] = np.array(z, dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    return frame


@pytest.fixture
def method():
    model = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster)
    model.set_convergence(1e-11)
    model.set_max_iter(300)
    return model


@pytest.mark.parametrize("geometry, pins", [(WATER, WATER_PINS), (ACROLEIN, ACROLEIN_PINS)])
def test_calc_forces_with_and_without_onsite(method, geometry, pins):
    frame = molecule(*geometry)
    outputs = []
    for rows, (energy, charges, forces) in zip((None, TABLE), pins, strict=True):
        method.set_onsite_correction(rows)
        f = method.calc_forces(frame).copy()
        outputs.append((method.last_energy(), np.array(method.last_charges()), f))
        assert method.last_scc_residual() <= method.tol
        np.testing.assert_allclose([frame.meta["energy"], method.last_energy()], energy, rtol=0, atol=1e-5)
        for q in (frame["atoms"]["charge"], method.last_charges()):
            np.testing.assert_allclose(q, charges, rtol=0, atol=1e-5)
        for v in (f, np.column_stack([frame["atoms"][axis] for axis in ("fx", "fy", "fz")])):
            np.testing.assert_allclose(v, forces, rtol=0, atol=1e-4)
    for k, limit in enumerate((1e-5, 1e-5, 1e-4)):
        np.testing.assert_allclose(
            outputs[1][k] - outputs[0][k], np.subtract(pins[1][k], pins[0][k]), rtol=0, atol=limit
        )


def test_calc_energy_toggle_and_changed_basis(method):
    method.set_onsite_correction(TABLE)
    frame = molecule(*WATER)
    assert method.calc_energy(frame).energy_ha * 27.211386245988 == pytest.approx(WATER_PINS[1][0], abs=1e-5, rel=0)
    method.set_onsite_correction([TABLE[0], TABLE[2]])
    with pytest.raises(ValueError, match="missing on-site"):
        method.calc_energy(molecule(*ACROLEIN))
    method.set_onsite_correction(None)
    assert method.onsite_correction is None
    method.calc_energy(frame)
    assert method.last_energy() == pytest.approx(WATER_PINS[0][0], abs=1e-5, rel=0)


def test_onsite_rotation_and_permutation(method):
    method.set_onsite_correction(TABLE)
    z, xyz = ACROLEIN
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    energy, q, f = ACROLEIN_PINS[1]
    method.calc_energy(molecule(*ACROLEIN))
    forces = method.calc_forces(molecule(z[::-1], xyz[::-1] @ rotation))
    np.testing.assert_allclose(forces, f[::-1] @ rotation, rtol=0, atol=1e-4)
    np.testing.assert_allclose(method.last_charges(), q[::-1], rtol=0, atol=1e-5)
    assert method.last_energy() == pytest.approx(energy, abs=1e-5, rel=0)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [TABLE[0]] * 2,
        [row(2, [0], [0])],
        [row(1, [1], [0])],
        [row(1, [0], [])],
        [row(8, [0, 1, 1, 0], [0, 1, 2, 0])],
        [row(7, [0, 1, 1, np.nan], [0] * 4)],
        [row(6, [0] * 3, [0] * 4)],
    ],
)
def test_set_onsite_correction_validates_before_replacement(method, bad):
    method.set_onsite_correction(TABLE)
    with pytest.raises(ValueError, match="on-site"):
        method.set_onsite_correction(bad)
    copy = method.onsite_correction
    copy.clear()
    assert method.onsite_correction[2].uu_ha == TABLE[2].uu_ha
    with pytest.raises(AttributeError):
        method.onsite_correction = None


def test_incompatible_options(method):
    cluster = se.DftbBoundary.cluster
    for model in (
        se.DFTB2(se.DftbSkSet.mio),
        se.DFTB2(se.DftbSkSet.threeob, cluster),
        se.DFTB2(se.DftbSkSet.mio, cluster, multiplicity=3),
        se.DFTB2(se.DftbSkSet.mio, cluster, electronic_temperature=10),
    ):
        with pytest.raises(ValueError, match="on-site"):
            model.set_onsite_correction(TABLE)
    u = [0.0] * 96
    u[8] = 1.0
    method.set_spin(u_eff=u)
    with pytest.raises(ValueError, match="u_eff"):
        method.set_onsite_correction(TABLE)
    method.set_spin()
    method.set_onsite_correction(TABLE)
    with pytest.raises(ValueError, match="u_eff"):
        method.set_spin(u_eff=u)
    with pytest.raises(ValueError, match="stress"):
        method.calc_stress(molecule(*WATER))
    with pytest.raises(ValueError, match="on-site"):
        method.td_casida(molecule(*WATER), 1)
