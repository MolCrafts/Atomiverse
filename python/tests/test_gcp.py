"""Molecular geometrical counterpoise through Evaluate."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

import atomiverse as atv

HF = atv.scf.GCP.Method.HF3c
PBEH = atv.scf.GCP.Method.PBEh3c


def _evaluate(method, numbers, xyz, *, units="electron", cutoff=60, skin=0.3, other=None):
    atoms = dict(zip("xyz", np.asarray(xyz, dtype=float).T, strict=True))
    if numbers is not None:
        atoms["atomic_number"] = np.asarray(numbers, dtype=np.uint32)
    frame = molpy.Frame({"atoms": atoms}, meta={"units_style": units}, box=molpy.Box.cube(150))
    driver = atv.Evaluate(units=units)
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, skin))
    driver.set_evaluator(atv.scf.GCP(method))
    if other is not None:
        driver.set_evaluator(atv.scf.GCP(other))
    driver.run(frame)
    return frame.meta["energy"], np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])


def test_run_mb16_43_02():
    # grimme-lab/gcp v2.3.1 test_gcp_3c_methods:test_pbeh3c, lines 116-117.
    # mstore v0.1.1 mb16_43.f90 mindless02, Bohr. Pure gCP energy in Hartree.
    energy, _ = _evaluate(
        PBEH,
        [1, 16, 5, 8, 12, 1, 1, 1, 14, 1, 5, 3, 9, 1, 1, 16],
        [
            [-1.79537625851198, -3.77866422935275, -1.07883558363403],
            [-2.68278833302782, 0.38892666265890, 1.66214865238427],
            [0.11484649791305, 1.48857933226955, 3.65660396510375],
            [-1.07998879593946, -0.16259121615748, -4.55703065871422],
            [0.60302832999383, 4.08816149622342, -0.02589373148029],
            [-1.22534089315880, -1.79981382478068, -3.70773173318592],
            [-1.33460982049866, -4.24819082475503, 2.72791902701083],
            [-0.16278082578516, 2.41267994179303, 5.69030695190570],
            [2.87802444057103, -0.33120525058830, 1.88311373530297],
            [0.68489327931487, 0.32790204044961, -4.20547693710673],
            [-1.20919773588330, -2.87253762561437, 0.94064204223101],
            [-3.25572604597922, 2.21241092990940, -2.86715549314771],
            [-1.83147468262373, 5.20527293771933, -2.26976270603341],
            [4.90885865772880, -1.92576561961811, 2.99069919443735],
            [1.26806242248758, -2.60409341782411, 0.55162805282247],
            [4.11956976339902, 1.59892866766766, -1.39117477789609],
        ],
    )
    assert energy == pytest.approx(0.020602039298887861, abs=1e-8, rel=0)


def test_run_mb16_43_05():
    # grimme-lab/gcp v2.3.1 test_gcp_hf_methods:test_hf_minix, lines 116-117.
    # mstore v0.1.1 mb16_43.f90 mindless05, Bohr. Pure gCP energy in Hartree.
    energy, _ = _evaluate(
        HF,
        [5, 15, 1, 1, 5, 15, 1, 17, 7, 1, 15, 14, 1, 1, 15, 7],
        [
            [0.68391902268453, 0.21679405065309, -2.81441127558071],
            [-2.67199537993843, -3.97743927106200, 0.03497540139192],
            [2.02325266152397, -0.16048070975416, -0.41980608052722],
            [4.26224346168617, 3.65384961705338, -2.81836810458488],
            [-2.80378310343644, 1.84796600006216, 0.15107304476153],
            [1.58317082705122, 3.77079801391042, -2.86230158107979],
            [2.63670178694113, 3.13142099211650, 2.24139937019049],
            [-6.27112533979613, -3.92471014080274, 1.62562669834852],
            [-0.92594349239390, -2.94451283088352, 2.60616476876177],
            [-1.79532342290201, -1.56841672860834, 3.65515689388732],
            [-3.01460634915379, -0.47748181717446, -2.44834110183776],
            [2.18249449208515, -2.23505035804805, 1.77725119258081],
            [3.26068149442689, -4.54078259646428, 0.57204329987377],
            [1.73744972267909, -1.18654391698320, -4.24063427353503],
            [0.94405328902426, 4.99525793054843, 1.18501287451328],
            [-1.83118967048165, 3.39933176543682, 1.75515887283605],
        ],
    )
    assert energy == pytest.approx(0.10104364899718374, abs=1e-8, rel=0)


def _dimer(method, z, r):
    # Closed forms for two identical normalized ns orbitals, S=exp(-x) P_n(x).
    # Kruse & Grimme (2012), grimme-lab/gcp v2.3.1 HF/MINIX and PBEh-3c tables.
    if method == PBEH:
        sigma, eta, alpha, beta = 1, 1.32492, 0.27649, 1.956
        damping = 1 / (1 + 0.25 * (2.9103 / 0.5291772083 / r) ** 6)
    else:
        sigma, eta, alpha, beta = 0.129, 1.1526, 1.1549, 1.1763
        damping = 1
    missing, virtual, exponent, coefficients = {
        1: (0.042400, 0.5, 1.2, [1, 1, 1 / 3]),
        6: (
            0.021740 if method == PBEH else 0.279950,
            12 if method == PBEH else 2,
            (1.7210 + 1.6105) / 2,
            [1, 1, 4 / 9, 1 / 9, 1 / 45],
        ),
        26: (0.360014, 8, (1.5465 + 1.1114 + 3.4537) / 3, [1, 1, 7 / 15, 2 / 15, 2 / 75, 1 / 225, 1 / 1575]),
    }[z]
    x = eta * exponent * r
    p = sum(t * x**k for k, t in enumerate(coefficients))
    dp = sum(k * t * x ** (k - 1) for k, t in enumerate(coefficients) if k)
    energy = 2 * sigma * missing * damping * math.exp(x / 2 - alpha * r**beta) / math.sqrt(virtual * p)
    slope = energy * (x * (1 - dp / p) / 2 - alpha * beta * r**beta + 6 * (1 - damping)) / r
    return energy, slope


@pytest.mark.parametrize("method,z,r", [(HF, 1, 2), (HF, 6, 3), (HF, 26, 4), (PBEH, 6, 3), (PBEH, 6, 6)])
def test_run_rotated_dimer(method, z, r):
    unit = np.array([2.0, -3.0, 6.0]) / 7
    expected, slope = _dimer(method, z, r)
    for direction in (1, -1):
        # Negative y crosses the cell face. Reverse both force rows too.
        xyz = np.array([np.zeros(3), r * unit])[::direction]
        energy, forces = _evaluate(method, [z, z], xyz)
        assert energy == pytest.approx(expected, abs=1e-8, rel=0)
        np.testing.assert_allclose(forces, [direction * slope * unit, -direction * slope * unit], atol=1e-6, rtol=0)


@pytest.mark.parametrize("method,active,limit2", [(HF, 26, 1138), (PBEH, 13, 297)])
def test_run_dimer_noise_screen(method, active, limit2):
    # C2 still contributes at the inner radius. The closed-form overlap puts
    # both directed weights below epsilon on either side of the fit-wide
    # bound ceil((log(sqrt(2) / epsilon**2) / alpha)**(2 / beta)) in Bohr².
    energy, forces = _evaluate(method, [6, 6], [[0, 0, 0], [active, 0, 0]])
    expected, slope = _dimer(method, 6, active)
    assert energy == pytest.approx(expected, rel=1e-12, abs=0)
    np.testing.assert_allclose(forces[:, 0], [slope, -slope], rtol=1e-12, atol=0)
    for r2 in (limit2 - 0.25, limit2 + 0.25):
        energy, forces = _evaluate(method, [6, 6], [[0, 0, 0], [math.sqrt(r2), 0, 0]])
        assert energy == 0
        np.testing.assert_array_equal(forces, 0)


@pytest.mark.parametrize("method", [HF, PBEH])
def test_run_rigid_fragments(method):
    def fragment(xs):
        return _evaluate(method, [6] * len(xs), [[x, 0, 0] for x in xs])

    first, f1 = fragment([0, 2])
    second, f2 = fragment([7, 9])
    together, _ = fragment([0, 2, 7, 9])
    cross = sum(_dimer(method, 6, r)[0] for r in (5, 7, 7, 9))
    assert together - first - second == pytest.approx(cross, abs=1e-8, rel=0)
    apart, forces = fragment([0, 2, 63, 65])
    assert apart - first - second == pytest.approx(0, abs=1e-8, rel=0)
    np.testing.assert_allclose(forces, np.vstack([f1, f2]), atol=1e-6, rtol=0)
    assert abs(f1[0, 0]) > 1e-6


def test_run_does_not_fold_a_long_bond_to_its_short_image():
    energy, forces = _evaluate(HF, [6, 6], [[-1, 0, 0], [147, 0, 0]])
    assert energy == 0
    np.testing.assert_array_equal(forces, 0)


def test_run_zero_missing_energy_still_supplies_virtuals():
    xyz = [[0, 0, 0], [3, 0, 0]]
    assert _evaluate(PBEH, [1, 1], xyz)[0] == 0
    energy, forces = _evaluate(PBEH, [1, 6], xyz)
    assert energy > 0
    reverse, swapped = _evaluate(PBEH, [6, 1], xyz[::-1])
    assert reverse == pytest.approx(energy, abs=1e-8, rel=0)
    np.testing.assert_allclose(swapped, forces[::-1], atol=1e-6, rtol=0)


@pytest.mark.parametrize("z", [44, 76])
def test_run_uses_fe_fit_for_lower_homologues(z):
    # gcp v2.3.1 gcp_call, lines 216-229. Ru and Os use the Fe table index.
    energy, forces = _evaluate(HF, [z, z], [[0, 0, 0], [4, 0, 0]], cutoff=61, skin=0)
    expected, slope = _dimer(HF, 26, 4)
    assert energy == pytest.approx(expected, abs=1e-8, rel=0)
    np.testing.assert_allclose(forces, [[slope, 0, 0], [-slope, 0, 0]], atol=1e-6, rtol=0)


def test_run_adds_both_terms_in_metal_units():
    bohr, hartree = 1 / 1.8897261245650618, 27.211386245988
    energy, forces = _evaluate(HF, [6, 6], [[0, 0, 0], [3 * bohr, 0, 0]], units="metal", cutoff=32, other=PBEH)
    e, slope = np.sum([_dimer(method, 6, 3) for method in (HF, PBEH)], axis=0)
    assert energy / hartree == pytest.approx(e, abs=1e-8, rel=0)
    np.testing.assert_allclose(forces * bohr / hartree, [[slope, 0, 0], [-slope, 0, 0]], atol=1e-6, rtol=0)


@pytest.mark.parametrize("cutoff,skin", [(None, 0.3), (59, 2), (60, 0)])
def test_run_requires_inclusive_list(cutoff, skin):
    with pytest.raises((ValueError, RuntimeError), match=r"neighbor|cutoff|skin"):
        _evaluate(HF, [1, 1], [[0, 0, 0], [2, 0, 0]], cutoff=cutoff, skin=skin)


@pytest.mark.parametrize("numbers", [None, [0], [87], [95]])
def test_run_requires_real_supported_nuclei(numbers):
    with pytest.raises((ValueError, RuntimeError), match=r"atomic_number|element"):
        _evaluate(HF, numbers, [[0, 0, 0]])


def test_run_rejects_coincident_centres():
    with pytest.raises((ValueError, RuntimeError), match=r"distinct|coincident"):
        _evaluate(HF, [1, 6], [[0, 0, 0], [0, 0, 0]])


def test_method_is_required_and_read_only():
    with pytest.raises(TypeError):
        atv.scf.GCP()
    term = atv.scf.GCP(PBEH)
    assert term.method == PBEH
    with pytest.raises(AttributeError):
        term.method = HF
