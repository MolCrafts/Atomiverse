"""Harmonic frequencies + RRHO thermochemistry from Python (spec: py-vib).

``atomiverse.vibration.Hessian`` is the CPU central-finite-difference
Hessian driver (``cpu::vib::Hessian``, ``include/atomiverse/cpu/vibration/
hessian.h``): it displaces every Cartesian coordinate by ±h (h is fixed at
1.0e-3 Å in ``displace_step.h:17``), differences the forces produced by
whatever evaluator sits in the force slot, symmetrizes, mass-weights,
projects out translations/rotations PySCF-style and diagonalizes. The
result object carries the wavenumbers, the normal modes, the Cartesian
Hessian and the rigid-rotor/harmonic-oscillator thermochemistry.

Mode count is the *projected* count, never "3N with five near-zero
entries": ``hessian_diagonalizer.cpp:236-284`` builds the
translation/rotation projector, QR-orthogonalizes it, and diagonalizes only
the complement, so ``frequencies`` has exactly 3N−6 entries (3N−5 for a
linear molecule; empty for a lone atom, which ``hessian_diagonalizer.cpp:
190-197`` short-circuits before the projector). A diatomic therefore reports
exactly one frequency.

Two Ar atoms at the Lennard-Jones minimum have a closed-form stretch:

    r_min = 2^(1/6) sigma
    k     = V''(r_min) = 72 eps / (2^(1/3) sigma^2)
    nu~   = sqrt(k / mu) / (2 pi c),      mu = m_Ar / 2

which is 26.456347759377 cm^-1 for eps = 0.0104 eV, sigma = 3.4 Å and
m_Ar = 39.948 amu with the CODATA-2014 constants of
``include/atomiverse/cpu/vibration/nist_constants.h``. The Hessian of every
other method against its forces is ``regressions/test_vibration.py``.

This domain looks up the mass by **atomic number**
and ignores the ``mass`` column.

Units: frequencies [cm^-1]; Hessian [eV/Å^2]; energies [Hartree];
entropies [Hartree/K]; positions [Å]; masses [amu].
"""

from __future__ import annotations

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from atomiverse._binding import _cpp, extension_available

skip_module_unless("ATV_BUILD_VIB", "ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut
from atomiverse.vibration import Hessian, HessianResult
from test_vibration_partial import chain
from test_vibration_partial import driver as chain_driver

# ── Ar dimer fixture parameters ───────────────────────────────────────
# The LJ parameters and the cutoff are the verified conftest values
# (conftest.py:84,101 — Ar, eps = 0.0104 eV, sigma = 3.4 Å, cutoff 8.5 Å).

_EPS_EV: float = 0.0104  # LJ well depth [eV]
_SIGMA_A: float = 3.4  # LJ sigma [Å]
_CUTOFF_A: float = 8.5  # pair cutoff [Å]
_SKIN_A: float = 1.0  # neighbor-list skin [Å]
_BOX_A: float = 40.0  # cubic cell edge [Å] (isolation: > 2 * cutoff)
_SHEARED_CELL = [[_BOX_A, 1.0, 0.0], [0.0, _BOX_A, 0.0], [0.0, 0.0, _BOX_A]]
_Z_AR: int = 18  # argon atomic number
#: IUPAC-2013 standard atomic weight of Ar. This is
#: what the domain looks up from Z; the frame's `mass` column is ignored.
_MASS_AR_AMU: float = 39.948

#: LJ minimum r_min = 2^(1/6) sigma = 3.816370964251868 Å.
_R_MIN_A: float = 2.0 ** (1.0 / 6.0) * _SIGMA_A

#: Analytic well curvature k = V''(r_min) = 72 eps / (2^(1/3) sigma^2)
#: [eV/Å^2]. Derivation: V'(r) = 4 eps (-12 sigma^12 / r^13 + 6 sigma^6 /
#: r^7); V''(r) = 4 eps (156 sigma^12 / r^14 - 42 sigma^6 / r^8); at
#: r = 2^(1/6) sigma this collapses to 4 eps 2^(-4/3) (78 - 42) / sigma^2.
_K_EV_PER_A2: float = 72.0 * _EPS_EV / (2.0 ** (1.0 / 3.0) * _SIGMA_A**2)

#: The pinned analytic stretch wavenumber [cm^-1], 14 significant digits.
_NU_ANALYTIC_CM1: float = 26.456347759377

# ── Tolerances ────────────────────────────────────────────────────────

#: Frequency window vs. the closed form. Budget: 2.12e-6 relative from the
#: h = 1e-3 Å central-difference truncation (see the module docstring).
_TOL_FREQ_REL: float = 1.0e-3


# ── Fixtures ──────────────────────────────────────────────────────────


def _ar_dimer_frame(atomic_number: int = _Z_AR) -> molpy.Frame:
    """Two Ar atoms on the z axis at exactly the LJ minimum separation.

    @param atomic_number Z written to the ``atomic_number`` column (the
           engine's atom type, and the key of the mass lookup).
    @return A molpy.Frame with x/y/z [Å], mass [amu] and atomic_number.
    """
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.zeros(2, dtype=np.float64))
    atoms.insert("y", np.zeros(2, dtype=np.float64))
    atoms.insert("z", np.array([0.0, _R_MIN_A], dtype=np.float64))
    # Present because MD-style frames carry it; the vibration domain reads
    # masses from Z and never touches this.
    atoms.insert("mass", np.full(2, _MASS_AR_AMU, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, atomic_number, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_BOX_A)
    return frame


@pytest.fixture
def ar_dimer_frame() -> molpy.Frame:
    """Ar2 at r_min — the analytic-frequency fixture."""
    return _ar_dimer_frame()


def _lj_hessian(**kwargs: str) -> Hessian:
    """Hessian driver wired to the conftest LJ evaluator + neighbor list.

    @param kwargs Forwarded to ``Hessian`` (``frequency_tsv`` /
           ``mode_xyz_prefix`` in the file-output cases).
    @return A configured, not-yet-run driver.
    """
    driver = Hessian(**kwargs)
    driver.set_evaluator(LJCut(_EPS_EV, _SIGMA_A, _CUTOFF_A))
    driver.set_neighbor(NeighborList(_CUTOFF_A, _SKIN_A))
    return driver


# ── File outputs: OFF unless a path is given ──────────────────────────


class TestFileOutputs:
    def test_no_files_written_by_default(
        self,
        ar_dimer_frame: molpy.Frame,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A default ``Hessian()`` writes NOTHING to the working directory.

        The C++ preset defaults to ``"frequencies.tsv"`` / prefix ``"mode"``
        (``src/cpu/vibration/hessian.cpp:75-79``), which litters the CWD of
        whoever imports the binding; the Python default is the empty path =
        no recorder output at all.
        """
        monkeypatch.chdir(tmp_path)
        _lj_hessian().run(ar_dimer_frame)

        assert not (tmp_path / "frequencies.tsv").exists()
        assert list(tmp_path.rglob("*.xyz")) == []
        stray = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
        assert stray == [], f"default Hessian() littered the CWD: {stray}"

    def test_frequency_tsv_written_when_path_given(self, ar_dimer_frame: molpy.Frame, tmp_path: Path) -> None:
        """A non-empty ``frequency_tsv`` writes the TSV, and it parses with
        the header + one row per mode + ``#`` trailer that
        ``src/cpu/vibration/frequency_report.cpp:29-49`` emits."""
        tsv = tmp_path / "f.tsv"
        result = _lj_hessian(frequency_tsv=str(tsv)).run(ar_dimer_frame)

        assert tsv.exists()
        lines = tsv.read_text(encoding="utf-8").splitlines()
        assert lines[0].split("\t") == ["index", "frequency_cm-1", "type"]

        rows = [ln.split("\t") for ln in lines[1:] if not ln.startswith("#")]
        assert len(rows) == int(result.frequencies.size)
        assert rows[0][0] == "0"
        assert float(rows[0][1]) == pytest.approx(float(result.frequencies[0]), rel=1.0e-12)
        assert rows[0][2] == "real"

        trailer = {ln[1:].split("\t")[0].strip(): ln[1:].split("\t")[1] for ln in lines if ln.startswith("#")}
        assert int(trailer["n_modes"]) == int(result.frequencies.size)
        assert int(trailer["n_imaginary"]) == result.n_imaginary
        assert float(trailer["zpe_hartree"]) == pytest.approx(result.zpe, rel=1.0e-12)

    def test_one_mode_xyz_per_real_mode(self, ar_dimer_frame: molpy.Frame, tmp_path: Path) -> None:
        """A non-empty ``mode_xyz_prefix`` writes one animation per REAL
        mode, named ``<prefix>_mode<k>.xyz``
        (``normal_mode_writer.h:75-77``; imaginary modes are skipped)."""
        prefix = tmp_path / "m"
        result = _lj_hessian(mode_xyz_prefix=str(prefix)).run(ar_dimer_frame)

        n_real = int(np.sum(np.asarray(result.frequencies) > 0.0))
        written = sorted(p.name for p in tmp_path.rglob("*.xyz"))
        assert written == ["m_mode0.xyz"]
        assert len(written) == n_real

        # Valid multi-frame XYZ: every frame starts with the atom count.
        first_line = (tmp_path / "m_mode0.xyz").read_text(encoding="utf-8").splitlines()[0]
        assert int(first_line.strip()) == 2


# ── Frame contract: fail loud on an element the mass table lacks ──────


@pytest.mark.parametrize("z", [43, 61, *range(84, 90), 93, 99])
@pytest.mark.parametrize("supplied", [False, True])
def test_unsupported_z_raises(z, supplied):
    frame = _ar_dimer_frame(atomic_number=z)
    message = rf"unsupported atomic number Z={z}\b"
    if supplied:
        with pytest.raises(ValueError, match=message):
            atv.vibration.Hessian(device="cpu").run_from_cartesian(frame, np.eye(6))
    else:
        with pytest.raises(ValueError, match=message):
            _lj_hessian(device="cpu").run(frame)


def _spring_dimer(a, b):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(_BOX_A)
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, 2.0]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    atoms.insert("atomic_number", np.array([a, b], dtype=np.uint32))
    atoms.insert("mass", np.ones(2))  # Deliberately inconsistent with Z.
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


# Meija et al., doi:10.1515/pac-2015-0305 (2013 weights, conventional Br).
# CODATA 2014, doi:10.1103/RevModPhys.88.035009. For V = 2(r-2)^2 eV,
# omega^2 = 4 e 1e20 N_A 1e3 (1/m1 + 1/m2). Pins are omega/(2 pi c 100).
@pytest.mark.parametrize("supplied", [False, True], ids=["run", "run_from_cartesian"])
@pytest.mark.parametrize(
    "a, b, stretch_cm",
    [
        (26, 26, 197.37081040813828),
        (29, 29, 185.0252342715337),
        (35, 35, 165.00260913919124),
        (53, 53, 130.92922950622037),
        (79, 79, 105.09421534918584),
        (26, 79, 158.113931867224),
        (29, 35, 175.3000261551273),
        (35, 53, 148.9434861983451),
        (53, 79, 118.71658948721863),
    ],
)
def test_heavy_dimer_stretch(a, b, stretch_cm, supplied):
    frame = _spring_dimer(a, b)
    driver = atv.vibration.Hessian(device="cpu")
    if supplied:
        s = np.array([1.0, 0, 0, -1, 0, 0])
        h = 4.0 * np.outer(s, s)
        result = driver.run_from_cartesian(frame, h)
        np.testing.assert_array_equal(result.hessian, h)
    else:
        driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
        result = driver.run(frame)
        assert result.hessian[0, 0] == pytest.approx(4.0, rel=1e-12)
    assert result.is_linear and result.n_imaginary == 0
    assert result.frequencies.shape == (1,)
    np.testing.assert_allclose(result.frequencies, [stretch_cm], rtol=1e-8, atol=0)
    if a == b:
        mass, digits = {26: (55.845, 3), 29: (63.546, 3), 35: (79.904, 3), 53: (126.90447, 5), 79: (196.966569, 6)}[a]
        omega = 2 * np.pi * 299792458 * 100 * result.frequencies[0]
        inferred = 8 * 1.6021766208e-19 * 1e20 * 6.022140857e23 * 1e3 / omega**2
        assert round(float(inferred), digits) == mass


def test_heavy_dimer_xyz_symbols(tmp_path):
    driver = atv.vibration.Hessian(device="cpu", mode_xyz_prefix=str(tmp_path / "heavy"))
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
    driver.run(_spring_dimer(26, 79))
    lines = (tmp_path / "heavy_mode0.xyz").read_text(encoding="utf-8").splitlines()
    assert [line.split()[0] for line in lines[2:4]] == ["Fe", "Au"]


# ── The force slot takes any bound evaluator ──────────────────────────


_DEVICES = ["cpu", "cuda"] if extension_available() and hasattr(_cpp, "_CudaHessian") else ["cpu"]


@pytest.mark.parametrize("device", _DEVICES)
def test_hessian_device_preserves_frame(device: str, ar_dimer_frame: molpy.Frame) -> None:
    driver = _lj_hessian(device=device)
    with pytest.raises(RuntimeError, match="no vibrational analysis"):
        driver.last_result()
    result = driver.run(ar_dimer_frame)
    assert isinstance(result, HessianResult)
    np.testing.assert_allclose(result.frequencies, [_NU_ANALYTIC_CM1], rtol=_TOL_FREQ_REL)
    assert result.n_atoms == 2 and result.is_linear and result.n_imaginary == 0
    assert result.normal_modes.shape == (6, 1)
    # Zero-point energy hc nu~/2 [Hartree]; 1 cm^-1 is 4.556335252767e-6 Hartree.
    assert result.zpe == pytest.approx(0.5 * result.frequencies[0] * 4.556335252767e-6, abs=1e-9)
    np.testing.assert_array_equal(driver.last_result().hessian, result.hessian)
    np.testing.assert_array_equal(ar_dimer_frame["atoms"]["z"], [0.0, _R_MIN_A])
    assert ar_dimer_frame.meta["units_style"] == "electronic"
    with pytest.raises(RuntimeError, match="already run"):
        driver.set_neighbor(NeighborList(_CUTOFF_A, _SKIN_A))


def test_run_partial_rejects_wrapping_a_fixed_atom():
    h = chain_driver()
    h.set_neighbor(NeighborList(2.0, 0.2))
    f = chain(1)
    f["atoms"]["x"] = np.array([-1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="wrapping"):
        h.run_partial(f)
    assert f["atoms"]["x"][0] == -1


def test_run_partial_preserves_interior_triclinic_anchor(ar_dimer_frame):
    frame = ar_dimer_frame
    frame.meta["units_style"] = "metal"
    atoms = frame["atoms"]
    atoms.insert("fixed", np.array([1, 0], dtype=np.int32))
    atoms["x"] = np.full(2, 8.1)
    atoms["y"] = np.full(2, 4.2)
    atoms["z"] = np.array([6.0, 6.0 + _R_MIN_A])
    driver = _lj_hessian(device="cpu")
    cubic = driver.run_partial(frame)
    frame.box = molpy.Box(molpy.core.Cell.matrix(_SHEARED_CELL))
    skew = driver.run_partial(frame)
    # LJ at r = r_min with one Ar fixed, h = 0.001 Å. The central difference gives
    # transverse V'(t)/t at t = sqrt(r²+h²) and axial [V'(r+h)-V'(r-h)]/(2h).
    # Python 3.12.3 decimal (50 digits), CODATA 2014, m = 39.948 u.
    expected = [0.003466164919209842, 0.003466164919209842, 18.70750261667969]
    np.testing.assert_allclose(skew.frequencies, expected, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(skew.frequencies, cubic.frequencies)
    np.testing.assert_array_equal(skew.hessian, cubic.hessian)


def test_run_partial_rejects_shear_of_locked_axis(ar_dimer_frame):
    frame = ar_dimer_frame
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box(molpy.core.Cell.matrix(_SHEARED_CELL))
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([7, 8], dtype=np.int32))
    atoms["x"] = np.full(2, 8.1)
    atoms["y"] = np.full(2, 0.0005)
    axes = molpy.Block()
    for key, value in (("tag", 7), ("fixed_x", 1), ("fixed_y", 0), ("fixed_z", 0)):
        axes.insert(key, np.array([value], dtype=np.int32))
    frame["fixed_axes"] = axes
    # The negative y displacement crosses the lower face and adds (1, 40, 0) Å.
    with pytest.raises(ValueError, match="wrapping"):
        _lj_hessian(device="cpu").run_partial(frame)


@pytest.mark.parametrize("device", _DEVICES)
def test_hessian_classical_sources_require_charges(device: str, ar_dimer_frame: molpy.Frame) -> None:
    driver = Hessian(device=device)
    driver.set_evaluator(atv.potentials.bond.Harmonic([1.0], [1.0]))
    driver.set_evaluator(atv.potentials.angle.Harmonic([1.0], [1.5]))
    driver.set_evaluator(atv.longrange.CoulLong(0.32, _CUTOFF_A))
    if hasattr(_cpp, "KSpaceEwald"):
        driver.set_evaluator(atv.longrange.KSpaceEwald(0.32))
    driver.set_neighbor(NeighborList(_CUTOFF_A, _SKIN_A))
    with pytest.raises(RuntimeError, match=r"atoms\.charge"):
        driver.run(ar_dimer_frame)


def test_hessian_rejects_invalid_device_or_cuda_output() -> None:
    with pytest.raises(ValueError, match="Unknown device"):
        Hessian(device="unknown")
    if "cuda" in _DEVICES:
        for name in ("frequency_tsv", "mode_xyz_prefix"):
            with pytest.raises(ValueError, match=name):
                Hessian(device="cuda", **{name: "modes"})
    else:
        with pytest.raises(ValueError, match="unavailable"):
            Hessian(device="cuda")


@pytest.mark.parametrize("device", _DEVICES)
def test_run_from_cartesian_owns_result_without_building_plan(ar_dimer_frame, device):
    driver = Hessian(device=device)
    stretch = np.array([0, 0, 1, 0, 0, -1])
    exact = _K_EV_PER_A2 * np.outer(stretch, stretch)
    matrix = np.zeros((6, 12))[:, ::2]
    matrix[:] = exact
    result = driver.run_from_cartesian(ar_dimer_frame, matrix)
    matrix[:] = 0
    np.testing.assert_array_equal(result.hessian, exact)
    np.testing.assert_allclose(result.frequencies, [_NU_ANALYTIC_CM1], rtol=1e-12, atol=0)
    assert result.zpe == result.g_tot == result.s_tot == 0
    driver.run_from_cartesian(ar_dimer_frame, -exact)
    assert driver.last_result().n_imaginary == 1
    assert result.n_imaginary == 0
    np.testing.assert_array_equal(result.hessian, exact)
    driver.set_evaluator(LJCut(_EPS_EV, _SIGMA_A, _CUTOFF_A))
    driver.set_neighbor(NeighborList(_CUTOFF_A, _SKIN_A))
    assert driver.run(ar_dimer_frame).zpe > 0
    after = driver.run_from_cartesian(ar_dimer_frame, exact[::-1, ::-1])
    np.testing.assert_array_equal(after.hessian, exact[::-1, ::-1])
    assert after.zpe == after.s_tot == driver.last_result().g_tot == 0
    with pytest.raises(ValueError, match="3N"):
        driver.run_from_cartesian(ar_dimer_frame, np.eye(3))
    np.testing.assert_array_equal(driver.last_result().hessian, after.hessian)


# Internal gradients x, y and z annihilate rigid motions and are mutually
# orthogonal in the inverse mass metric. For H = sum K g g^T, set
# S = sum g_i²/m_i and T = sum g_i²/m_i². Then λ = K S, μ = S/T, k = K S²/T.
# Pins from 65-digit decimal sums with IUPAC 2013 masses and CODATA 2014
# (Mohr et al., Rev. Mod. Phys. 88, 035009), ν = sign(λ) sqrt(|λ| e 1e20 / amu_kg)/(2π c_cm/s).
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_mode_properties_of_orthogonal_springs(n, reverse):
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])[:n]
    numbers = np.array([8, 1, 6], dtype=np.uint32)[:n]
    oxygen, hydrogen, carbon = 15.999, 1.008, 12.011
    x = np.array([-1, 0, 0, 1, 0, 0, 0, 0, 0])
    y = np.array([0, -1, 0, 0, 0, 0, 0, 1, 0])
    t = np.array([1, 1, 0, 0, -1, 0, -1, 0, 0])
    z = t + hydrogen / (oxygen + hydrogen) * x + carbon / (oxygen + carbon) * y
    count = 1 if n == 2 else 3
    gradients = np.array([z, y, x])[-count:, : 3 * n]
    order = np.arange(n)[::-1] if reverse else np.arange(n)
    gradients = gradients.reshape(count, n, 3)[:, order].reshape(count, 3 * n)
    h = sum(k * np.outer(g, g) for k, g in zip([-2, 3, 4][-count:], gradients, strict=True))
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz[order].T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", numbers[order])
    atoms.insert("mass", np.full(n, 99.0))  # Deliberately inconsistent with Z.
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_BOX_A)
    result = atv.vibration.Hessian(device="cpu").run_from_cartesian(frame, h)
    masses = np.array([oxygen, hydrogen, carbon])[order]
    modes = gradients.T / np.sqrt(np.repeat(masses, 3))[:, None]
    modes /= np.linalg.norm(modes, axis=0)
    overlap = np.sum(result.normal_modes * modes, axis=0)
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-8, atol=0)
    for values, pins in (
        (result.frequencies, [-797.6361888020112, 344.8349350783096, 1071.0191711771556]),
        (result.reduced_masses, [1.169136687937213, 13.44847911005504, 1.067271439355588]),
        (result.force_constants, [-2.735362139590429, 5.880788099262058, 4.502038661424396]),
    ):
        assert values.dtype == np.float64 and values.shape == (count,)
        np.testing.assert_allclose(values, pins[-count:], rtol=1e-8, atol=0)


def test_mode_properties_are_independent_snapshots(ar_dimer_frame):
    driver = atv.vibration.Hessian(device="cpu")
    flat = driver.run_from_cartesian(ar_dimer_frame, np.zeros((6, 6)))
    last = driver.last_result()
    driver.run_from_cartesian(_ar_dimer_frame(1), np.eye(6))
    for name, expected in (("reduced_masses", _MASS_AR_AMU), ("force_constants", 0.0)):
        with pytest.raises(AttributeError):
            setattr(flat, name, np.ones(1))
        getattr(flat, name)[:] = -1
        for result in (flat, last):
            np.testing.assert_allclose(getattr(result, name), [expected], rtol=1e-8, atol=0)
    np.testing.assert_allclose(driver.last_result().reduced_masses, [1.008], rtol=1e-8, atol=0)


# Ideal-gas RRHO closed form evaluated with 70-digit Decimal arithmetic
# (Python 3.12.3, CODATA-2014). For m = 1.008 amu and longitudinal springs
# of stiffness k [eV/Å²], the bond Gram matrix has diagonal 2 and triangle
# off-diagonals 1/2. Thus lambda = 2k or (3k/2, 3k/2, 3k). Each lambda > 0
# adds kB*x²*exp(-x)/(1-exp(-x))², x = hbar*sqrt(lambda*e*1e20/m_kg)/(kB*T).
@pytest.mark.parametrize(
    "n, k, temperature, cv, cp",
    [
        (1, 0, 298.15, 4.750215777928533e-6, 7.917026296547554e-6),
        (2, 4, 5, 7.917026296547554e-6, 1.1083836815166576e-5),
        (2, 4, 298.15, 8.049982446186596e-6, 1.1216792964805618e-5),
        (2, 4, 5000, 1.103709482014842e-5, 1.4203905338767442e-5),
        (3, 4, 5, 9.500431555857065e-6, 1.2667242074476087e-5),
        (3, 4, 298.15, 1.0057850045573768e-5, 1.322466056419279e-5),
        (3, 4, 5000, 1.8860791555851354e-5, 2.2027602074470376e-5),
        (2, -4, 298.15, 7.917026296547554e-6, 1.1083836815166576e-5),
        (2, 0, 298.15, 7.917026296547554e-6, 1.1083836815166576e-5),
        (2, 1e-36, 298.15, 1.1083836815166576e-5, 1.4250647333785598e-5),
    ],
)
def test_heat_capacities_from_hydrogen_springs(n, k, temperature, cv, cp):
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0]])[:n]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", np.ones(n, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_BOX_A)
    h = np.zeros((3 * n, 3 * n))
    for i in range(n):
        for j in range(i):
            bond = np.zeros_like(xyz)
            bond[i] = xyz[i] - xyz[j]  # all bonds have unit length
            bond[j] = -bond[i]
            h += k * np.outer(bond, bond)
    result = atv.vibration.Hessian(temperature=temperature).run_from_cartesian(frame, h)
    np.testing.assert_allclose((result.cv_tot, result.cp_tot), (cv, cp), rtol=1e-8, atol=0)
    np.testing.assert_allclose(result.heat_capacities(temperature=temperature), (cv, cp), rtol=1e-8, atol=0)
    if n == 1:
        assert result.reduced_masses.shape == result.force_constants.shape == (0,)
    assert result.n_imaginary == int(k < 0)
    assert result.zpe == result.g_tot == result.s_tot == 0


def test_heat_capacities_of_connected_springs(bonded_frame):
    # Connect all four carbons. Zero-rest springs give every internal mode
    # positive curvature, so at high T each contributes kB in addition to 3 kB.
    bonds = molpy.Block()
    bonds.insert("atomi", np.arange(3, dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, 4, dtype=np.uint32))
    bonds.insert("type_id", np.zeros(3, dtype=np.uint32))
    bonded_frame["bonds"] = bonds
    bonded_frame.meta["units_style"] = "metal"
    temperature = 298.15
    driver = atv.vibration.Hessian(temperature=temperature)
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [0.0]))
    result = driver.run(bonded_frame)
    # With equal masses each mode is already a unit Cartesian direction.
    modes = result.normal_modes
    np.testing.assert_allclose(result.reduced_masses, 12.011, rtol=1e-8, atol=0)
    curvature = np.sum(modes * (result.hessian @ modes), axis=0)
    np.testing.assert_allclose(result.force_constants, curvature, rtol=1e-8, atol=0)
    kb = (result.h_tot - result.u_tot) / temperature
    cv, cp = result.heat_capacities(temperature)
    assert (result.cv_tot, result.cp_tot) == (cv, cp)
    assert cp - cv == pytest.approx(kb, rel=1e-12, abs=0)
    hot_cv, _ = result.heat_capacities(1e9)
    assert hot_cv == pytest.approx((3 * result.n_atoms - 3) * kb, rel=1e-10, abs=0)


def test_heat_capacities_reuse_owned_spectrum(ar_dimer_frame):
    driver = _lj_hessian()
    first = driver.run(ar_dimer_frame)
    spectrum = first.frequencies.copy()
    capacity = first.heat_capacities(298.15)
    assert first.heat_capacities(5)[0] < capacity[0]
    driver.run_from_cartesian(ar_dimer_frame, -first.hessian)
    assert (first.cv_tot, first.cp_tot) == capacity
    assert first.heat_capacities(298.15) == capacity
    np.testing.assert_array_equal(first.frequencies, spectrum)
    assert first.zpe > 0
    with pytest.raises(ValueError, match="temperature"):
        first.heat_capacities(0)


def test_heat_capacities_at_zero_configured_temperature(ar_dimer_frame):
    result = Hessian(temperature=0).run_from_cartesian(ar_dimer_frame, np.zeros((6, 6)))
    for name in ("cv_tot", "cp_tot"):
        with pytest.raises(ValueError, match="temperature"):
            getattr(result, name)


@pytest.mark.parametrize("device", _DEVICES)
def test_run_from_cartesian_rejects_invalid_input(ar_dimer_frame, device):
    driver = Hessian(device=device)
    with pytest.raises(TypeError):
        driver.run_from_cartesian(ar_dimer_frame, np.eye(6, dtype=np.float32))
    with pytest.raises(ValueError, match="3N"):
        driver.run_from_cartesian(ar_dimer_frame, np.eye(5))
    for bad in (np.triu(np.ones((6, 6))), np.full((6, 6), np.nan), np.full((6, 6), np.inf)):
        with pytest.raises(ValueError, match="finite and symmetric"):
            driver.run_from_cartesian(ar_dimer_frame, bad)
    with pytest.raises(RuntimeError, match="no vibrational analysis"):
        driver.last_result()
