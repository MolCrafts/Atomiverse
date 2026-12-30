"""Python PW entry points, Frame publication and existing workflow checks.

The Si2 fixture keeps a=5.43 Å, a primitive FCC cell, a +.08 Å displacement,
GTH-PBE-q4, Gamma, 8/32 Ry, eight electrons and four fixed-occupation bands.
LSDA means Slater exchange plus VWN5 correlation. Energy and all six force
components are compared with an actual QE7.5 execution recorded in
``tests/data/pw/si2_fcc_qe75_reference.json``. The reference uses
QE's native GTH reader and records input, stdout, executable/source hashes
and settings.
The force reference sums the printed contributions before QE's subtraction
of the total force; that subtraction cannot validate translation invariance.

The original bounds remain 1e-3 eV for energy and 5e-3 eV/Å for each force
component. This fixture is not a claim of cutoff-converged Si material
properties; force, net force and stress against the energy are the ``pw`` row
of ``regressions/``.

``PWResult.energy`` is Ry, ``energy_ha`` is Hartree; Frame energy is eV,
forces are eV/Å, and returned stress is eV/Å³. Frame stress stores the
extensive virial in eV.
"""

from __future__ import annotations

import json
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

_HAS_PW: bool = extension_available() and hasattr(_cpp, "PW")

if _HAS_PW:
    from atomiverse.pw import (
        D2,
        PW,
        TS,
        BerryPolarization,
        BerryPolarizationResult,
        GthPseudopotential,
        MonkhorstPack,
        PeriodicWannier,
        PeriodicWannierResult,
        PWResult,
    )


# ── Fixture geometry / settings ──────

#: Si lattice constant [Å].
_A: float = 5.43
#: Displacement of atom 1 along x [Å] so the forces are non-zero and the KB
#: projectors are exercised.
_STRETCH: float = 0.08
#: In-tree analytic GTH parameterization for Si (no external file).
_GTH_SI: str = "GTH-PBE-q4"
_ECUT_RY: float = 8.0
_TOL: float = 1.0e-6
_MAX_ITER: int = 40

#: Hartree → eV, include/atomiverse/core/units.h:40.
_HARTREE_EV: float = 27.211386245988

# ── Independently executed QE reference ──────────────────────────────

_QE_REFERENCE = json.loads(
    (Path(__file__).resolve().parents[2] / "tests/data/pw/si2_fcc_qe75_reference.json").read_text()
)
_QE_LSDA = next(run for run in _QE_REFERENCE["runs"] if run["name"] == "lsda14")
#: Preserve each component, including its sign; do not use a native freeze.
_PIN_FORCE_EV_A = np.asarray(_QE_LSDA["preprojection_forces_ry_bohr"]) * (0.5 * _HARTREE_EV / 0.529177210903)
_TOL_FORCE_PIN_EV_A: float = 5.0e-3
_PIN_FORCE_PATH_ENERGY_EV: float = _QE_LSDA["energy_ry"] * 0.5 * _HARTREE_EV
_TOL_PIN_ENERGY_EV: float = 1.0e-3

# ── Single-H cell ─────────────────────────

_H_BOX_A: float = 6.0
_GTH_H: str = "GTH-PBE-q1"
_H_ECUT_RY: float = 5.0
_H_MIX_BETA: float = 0.5
_H_MAX_ITER: int = 60
#: One unpaired electron ⇒ N↑ − N↓ = multiplicity − 1 = 1 with fixed
#: occupations.
_H_MULTIPLICITY: int = 2
_PIN_H_MAGNETIZATION: float = 1.0
_TOL_MAGNETIZATION: float = 1.0e-6

# ── PW BOMD budget (pw-bomd-h speed settings, Si2 geometry) ──────────

_BOMD_DT_FS: float = 0.5
_BOMD_TOL: float = 1.0e-4
_BOMD_MAX_ITER: int = 12

#: The four ATV::electronic::Smearing spellings.
_SMEARING_NAMES: tuple[str, ...] = (
    "none",
    "fermi_dirac",
    "methfessel_paxton",
    "gaussian",
)


# ── Frame / method builders ──────────────────────────────────────────


def _si2_frame(stretch: float, with_box: bool = True, *, a3: float = 0.0) -> molpy.Frame:
    """Two-atom Si fcc primitive cell as a ``molpy.Frame``.

    Rows
    [[0,a/2,a/2],[a/2,0,a/2],[a/2,a/2,0]] (symmetric, so the row/column
    convention of the cell matrix cannot flip the fixture), Si at the origin
    and at (a/4 + *stretch*, a/4, a/4).

    @param stretch: Displacement of atom 1 along x [Å]; 0 is the ideal
        diamond geometry.
    @param a3: Additional fractional displacement along the third cell vector.
    @param with_box: When false the cell is left unset — the reachable
        degenerate case for the fail-loud gate (molpy itself refuses a
        singular cell matrix, raising ValueError("SingularCell")).
    @return molpy.Frame with x/y/z [Å], mass [amu] and atomic_number columns.
    """
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, _A / 4.0 + stretch + a3 * _A / 2], dtype=np.float64))
    atoms.insert("y", np.array([0.0, _A / 4.0 + a3 * _A / 2], dtype=np.float64))
    atoms.insert("z", np.array([0.0, _A / 4.0], dtype=np.float64))
    atoms.insert("mass", np.full(2, 28.0855, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
    frame["atoms"] = atoms
    if with_box:
        half = _A / 2.0
        frame.box = molpy.Box(molpy.core.Cell.matrix([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]))
    return frame


def _si2_method(xc: str = "PBE") -> PW:
    """``PW`` carrying the pinned Si2 settings: identity as constructor
    arguments, the SCF tuned by the set_* methods.

    @param xc: Exchange-correlation functional name (identity, fixed at
        construction).
    """
    pw = PW(potentials=[GthPseudopotential(14, _GTH_SI)], ecut_ry=_ECUT_RY, xc=xc)
    pw.set_convergence(_TOL)
    pw.set_max_iter(_MAX_ITER)
    return pw


def _si2_bomd_method() -> PW:
    """The same method at the BOMD speed settings (tol 1e-4, max_iter 12) — a step must stay ~0.3 s."""
    pw = _si2_method()
    pw.set_convergence(_BOMD_TOL)
    pw.set_max_iter(_BOMD_MAX_ITER)
    return pw


def _h_atom_frame() -> molpy.Frame:
    """One H atom at the origin of a 6 Å cube."""
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("x", np.zeros(1, dtype=np.float64))
    atoms.insert("y", np.zeros(1, dtype=np.float64))
    atoms.insert("z", np.zeros(1, dtype=np.float64))
    atoms.insert("mass", np.full(1, 1.008, dtype=np.float64))
    atoms.insert("atomic_number", np.full(1, 1, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_H_BOX_A)
    return frame


# ── Parameters `cpu::pw::PW` publishes ───────────────────────


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwKnobDefaults:
    """The read-only properties report the C++ defaults."""

    def test_cuda_rejects_host_stepped_scf(self) -> None:
        if hasattr(_cpp, "CudaPW"):
            frame = _si2_frame(0)
            for mesh, filling in [(1, "gaussian"), (2, "methfessel_paxton")]:
                method = _cpp.CudaPW(potentials=_si2_method().potentials, ecut_ry=_ECUT_RY)
                method.set_k_points(MonkhorstPack((mesh, mesh, mesh), gamma_centered=True))
                method.set_smearing(filling)
                for solve in (method.calc_energy, method.calc_forces, method.calc_stress):
                    with pytest.raises(ValueError, match="CudaPW requires"):
                        solve(frame)

    def test_ts_constructor(self) -> None:
        args = {"potentials": _si2_method().potentials, "ecut_ry": _ECUT_RY}
        assert TS().shell_tolerance_ha == 1e-8
        for cls in [PW] + ([_cpp.CudaPW] if hasattr(_cpp, "CudaPW") else []):
            method = cls(**args, dispersion=TS(shell_tolerance_ha=2e-9))
            assert method.dispersion.shell_tolerance_ha == 2e-9
            result = method.last_result
            assert result.ts_energy_ha == 0
            assert result.ts_volumes == result.ts_ratios == []
            with pytest.raises(AttributeError):
                result.ts_energy_ha = 1
            with pytest.raises(ValueError, match="TS"):
                cls(**args, dispersion=TS(0))

    def test_d2_constructor(self) -> None:
        method = _si2_method()
        assert method.dispersion is None
        args = {"potentials": method.potentials, "ecut_ry": _ECUT_RY}
        assert PW(**args, dispersion=None).dispersion is None
        defaults = D2()
        assert (defaults.scale, defaults.cutoff_bohr, defaults.elements) == (0.75, 200, {})
        overrides = {14: (0.0, 3.1), 6: (32.0, 2.6)}
        pw = PW(**args, dispersion=D2(scale=0.82, cutoff_bohr=17.3, elements=overrides))
        overrides.clear()
        pw.dispersion.elements.clear()
        assert pw.dispersion.elements == {14: (0.0, 3.1), 6: (32.0, 2.6)}
        assert pw.dispersion.scale == 0.82
        assert pw.dispersion.cutoff_bohr == 17.3
        with pytest.raises(AttributeError):
            pw.dispersion.scale = 1.0

    @pytest.mark.parametrize(
        "params",
        [
            {"scale": -1},
            {"cutoff_bohr": 0},
            {"elements": {87: (1, 1)}},
            {"elements": {14: (-1, 1)}},
            {"elements": {14: (1, 0)}},
        ],
    )
    def test_pw_rejects_invalid_d2(self, params) -> None:
        model = D2(**params)
        with pytest.raises(ValueError, match="PW D2"):
            PW(potentials=_si2_method().potentials, ecut_ry=_ECUT_RY, dispersion=model)

    def test_xc_defaults_to_pbe(self) -> None:
        """``xc`` is a functional *name* on the Python surface; the C++
        default is ``XCType::PBE``."""
        assert _si2_method().xc == "PBE"
        assert not _si2_method().rounded_pw92

    def test_qe_pw92_requires_pbe_correlation(self) -> None:
        args = {"potentials": [GthPseudopotential(14, _GTH_SI)], "ecut_ry": _ECUT_RY}
        pw = PW(**args, rounded_pw92=True)
        assert pw.rounded_pw92
        with pytest.raises(AttributeError):
            pw.rounded_pw92 = False
        blyp = PW(**args, xc="BLYP")
        assert blyp.xc == "BLYP" and not blyp.rounded_pw92
        for name in ("LSDA", "BLYP"):
            with pytest.raises(ValueError, match="rounded_pw92"):
                PW(**args, xc=name, rounded_pw92=True)

    def test_spin_defaults_to_restricted(self) -> None:
        """Default is restricted; the electron count decides the multiplicity."""
        pw = _si2_method()
        assert pw.spin_polarized is False
        assert pw.multiplicity is None

    def test_smearing_defaults_to_none(self) -> None:
        """Fixed occupations by default."""
        assert _si2_method().smearing == "none"

    def test_smearing_parameter_defaults(self) -> None:
        """Width [Ry], MP order and extra bands."""
        pw = _si2_method()
        assert pw.degauss == pytest.approx(0.02)
        assert pw.mp_order == 1
        assert pw.extra_bands == 4


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwKnobRoundTrip:
    """set_* → read-back through the property (pass-through only)."""

    @pytest.mark.parametrize("name", ["LSDA", "PZ81", "PBE", "PW86PBE"])
    def test_xc_name_roundtrip(self, name: str) -> None:
        """A supported functional name survives the enum mapping."""
        assert _si2_method(xc=name).xc == name

    def test_xc_unknown_raises(self) -> None:
        """An unsupported functional fails loud at construction and lists the
        supported names — same no-fallback contract as RKS(xc=...)
        (xc_names.h)."""
        with pytest.raises(ValueError, match=r"LSDA|PBE"):
            _si2_method(xc="NOTAFUNCTIONAL")
        with pytest.raises(ValueError, match="supported: ") as error:
            _si2_method(xc="WB97M")
        assert "WB97M" not in str(error.value).split("supported: ")[1]

    @pytest.mark.parametrize("name", _SMEARING_NAMES)
    def test_smearing_name_roundtrip(self, name: str) -> None:
        """Every ``ATV::electronic::Smearing`` spelling round-trips."""
        pw = _si2_method()
        pw.set_smearing(name)
        assert pw.smearing == name

    def test_smearing_parameters_roundtrip(self) -> None:
        """Width [Ry] and Methfessel-Paxton order belong to the smearing kind."""
        pw = _si2_method()
        pw.set_smearing("gaussian", width_ry=0.01, order=2)
        pw.set_extra_bands(8)
        assert pw.smearing == "gaussian"
        assert pw.degauss == pytest.approx(0.01)
        assert pw.mp_order == 2
        assert pw.extra_bands == 8

    def test_density_cutoff(self) -> None:
        args = {"potentials": _si2_method().potentials, "ecut_ry": 12}
        assert PW(**args).ecutrho_ry == PW(**args, ecutrho_ry=48).ecutrho_ry == 48
        pw = PW(**args, ecutrho_ry=72)
        assert pw.ecutrho_ry == 72
        with pytest.raises(AttributeError):
            pw.ecutrho_ry = 48
        for cutoff in (0, 47.99, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="ecutrho_ry"):
                PW(**args, ecutrho_ry=cutoff)

    def test_fft_grid_roundtrip(self) -> None:
        """Explicit density/XC grid (QE nr1/nr2/nr3); None is automatic."""
        pw = _si2_method()
        assert pw.fft_grid is None
        pw.set_grid((60, 64, 72))
        assert tuple(pw.fft_grid) == (60, 64, 72)

    @pytest.mark.parametrize("axis", range(3))
    def test_fft_grid_rejects_undersized_axis(self, axis: int) -> None:
        pw = _si2_method()
        grid = [24, 28, 30]
        grid[axis] = 2
        pw.set_grid(grid)
        with pytest.raises(ValueError, match="fft_grid"):
            pw.calc_energy(_si2_frame(_STRETCH))

    def test_forces_rechecks_grid_after_run(self) -> None:
        frame = _si2_frame(_STRETCH)
        pw = _si2_method()
        assert pw.calc_energy(frame).converged
        pw.set_grid((24, 2, 30))
        with pytest.raises(ValueError, match="fft_grid"):
            pw.calc_forces(frame)

    def test_spin_knobs_roundtrip(self) -> None:
        """Collinear switch + multiplicity."""
        pw = _si2_method()
        pw.set_spin(True, multiplicity=3)
        assert pw.spin_polarized is True
        assert pw.multiplicity == 3


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwIdentity:
    """Pseudopotential, cutoff and functional are constructor arguments, fixed
    afterwards."""

    def test_identity_reads_back(self) -> None:
        pw = _si2_method(xc="LSDA")
        assert pw.potentials[0].atomic_number == 14
        assert pw.potentials[0].valence == 4
        assert pw.ecut_ry == pytest.approx(_ECUT_RY)
        assert pw.k_points.mesh == [1, 1, 1]
        assert pw.xc == "LSDA"

    @pytest.mark.parametrize("name", ["potentials", "ecut_ry", "k_points", "xc"])
    def test_identity_is_read_only(self, name: str) -> None:
        pw = _si2_method()
        with pytest.raises(AttributeError):
            setattr(pw, name, getattr(pw, name))

    def test_no_pseudopotential_raises(self) -> None:
        with pytest.raises(TypeError):
            PW(ecut_ry=_ECUT_RY)

    def test_null_pseudopotential_raises(self) -> None:
        with pytest.raises((TypeError, ValueError)):
            PW(potentials=None, ecut_ry=_ECUT_RY)


# ── forces(frame): (N,3) [eV/Å] + write-back ─────────────────────────


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwForces:
    """``PW.calc_forces(frame)`` — analytic local + Ewald + KB ionic forces.

    Each fixture is class-scoped: one SCF plus the nonlocal band re-solve is
    the expensive part (~0.5 s on this cell). They are ``@staticmethod``
    because a class-scoped fixture written as an instance method binds an
    instance pytest throws away before the tests run.
    """

    def test_forces_recertify_spin_bands_after_geometry_change(self) -> None:
        """An empty minority seed still requires four frozen roots per spin."""
        frame = _h_atom_frame()
        pw = PW(potentials=[GthPseudopotential(1, _GTH_H)], ecut_ry=6, xc="PBE")
        pw.set_spin(True, multiplicity=2)
        pw.set_smearing("methfessel_paxton", width_ry=0.04)
        pw.set_extra_bands(3)
        pw.set_grid([72] * 3)
        pw.set_mixing(0.35)
        pw.set_convergence(1e-9)
        pw.set_max_iter(250)
        for length in (4.21, 4.3):
            frame.box = molpy.Box(molpy.core.Cell.matrix([[length, 0.3, 0.2], [0.0, 4.0, 0.1], [0.0, 0.0, 3.8]]))
            forces = pw.calc_forces(frame)
            assert pw.last_result.converged
            assert pw.last_result.n_elec_occ == pytest.approx(1.0, abs=1e-7)
            assert pw.last_result.magnetization > 0.99
            np.testing.assert_allclose(forces, np.zeros((1, 3)), atol=1e-5)

    def test_lsda_energy_and_forces_match_qe(self) -> None:
        """Actual QE7.5 total energy and preprojection forces, every component
        at the original bound; both are published on the Frame."""
        frame = _si2_frame(_STRETCH)
        pw = _si2_method(xc="LSDA")
        pw.build(frame)
        forces = pw.calc_forces(frame)
        np.testing.assert_allclose(forces, _PIN_FORCE_EV_A, atol=_TOL_FORCE_PIN_EV_A, rtol=0)
        written = np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])
        np.testing.assert_allclose(written, forces, atol=1e-4, rtol=0)
        assert frame.meta["energy"] == pytest.approx(_PIN_FORCE_PATH_ENERGY_EV, abs=_TOL_PIN_ENERGY_EV)

    def test_blyp_stress(self) -> None:
        """MP1 stress in eV/Å³ and the extensive Frame virial in eV for the C++ H3 quartet seed."""
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box(molpy.core.Cell.matrix([[4.2, 0.3, 0.2], [0.0, 4.0, 0.1], [0.0, 0.0, 3.8]]))
        atoms = molpy.Block()
        atoms.insert("x", np.array([1.2, 2.1, 1.6]))
        atoms.insert("y", np.array([1.1, 1.6, 2.25]))
        atoms.insert("z", np.array([1.0, 1.3, 1.8]))
        atoms.insert("mass", np.full(3, 1.008))
        atoms.insert("atomic_number", np.full(3, 1, dtype=np.uint32))
        frame["atoms"] = atoms
        pw = atv.pw.PW(xc="BLYP", potentials=[atv.pw.GthPseudopotential(1, _GTH_H)], ecut_ry=6, ecutrho_ry=24)
        pw.set_grid((72,) * 3)
        pw.set_mixing(0.55)
        pw.set_max_iter(250)
        pw.set_convergence(1e-9)
        pw.set_spin(True, multiplicity=4)
        pw.set_smearing("methfessel_paxton", width_ry=0.02, order=1)
        pw.set_extra_bands(3)
        stress = pw.calc_stress(frame)
        assert pw.last_result.converged
        assert pw.xc == "BLYP" and pw.multiplicity == 4
        assert pw.smearing == "methfessel_paxton" and pw.mp_order == 1
        assert pw.degauss == pytest.approx(0.02) and pw.extra_bands == 3
        assert stress.shape == (6,)
        assert stress[5] == pytest.approx(0.02358196, abs=2e-3, rel=0)
        np.testing.assert_allclose(frame.meta["stress"], stress * frame.box.volume(), atol=1e-12, rtol=0)

    def test_stress_publishes_the_extensive_virial(self) -> None:
        """The returned stress is per volume [eV/Å³], the Frame's is not [eV];
        the atoms stay where they are."""
        frame = _si2_frame(_STRETCH)
        x = np.array(frame["atoms"]["x"])
        stress = _si2_method().calc_stress(frame)
        assert stress.shape == (6,)
        np.testing.assert_allclose(frame.meta["stress"], stress * frame.box.volume())
        np.testing.assert_array_equal(frame["atoms"]["x"], x)


# ── PWResult channels beyond energy ──────────────────────────────────


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwResultFields:
    """The ``PWResult`` members that the binding never
    exposed: magnetization, e_fermi, n_elec_occ, e_entropy, n_kpts."""

    @pytest.fixture(scope="class")
    @staticmethod
    def si2_result() -> PWResult:
        """One restricted, fixed-occupation SCF on the stretched cell."""
        frame = _si2_frame(_STRETCH)
        pw = _si2_method()
        pw.build(frame)
        result = pw.calc_energy(frame)
        assert frame.meta["energy"] == pytest.approx(result.energy * 13.605693, rel=1e-12)
        return result

    if _HAS_PW and hasattr(_cpp, "CudaPW"):

        @pytest.mark.parametrize(
            "spin, filling, multiplicity",
            [
                (False, "fermi_dirac", 1),
                (True, "none", 3),
                (True, "fermi_dirac", 3),
            ],
        )
        def test_cuda_spin_population(self, spin, filling, multiplicity):
            method = _cpp.CudaPW(potentials=_si2_method().potentials, ecut_ry=_ECUT_RY)
            method.set_spin(spin, multiplicity=multiplicity)
            method.set_smearing(filling, width_ry=0.02)
            result = method.calc_energy(_si2_frame(_STRETCH))
            assert result.n_elec_occ == pytest.approx(8, abs=1e-9)
            if spin and filling != "none":
                alpha, beta = np.asarray(result.scf_occupations).reshape(2, -1)
                assert beta.sum() == pytest.approx(result.n_dn, abs=1e-12)
                assert alpha.sum() - beta.sum() == pytest.approx(result.magnetization, abs=1e-12)
            else:
                assert result.scf_occupations == []
                assert result.n_dn == pytest.approx(3 if spin else 4, abs=1e-12)

    def test_n_kpts_is_one_at_gamma(self, si2_result: PWResult) -> None:
        """The default mesh is Γ only, so the Monkhorst-Pack set has a
        single member."""
        assert si2_result.n_kpts == 1

    def test_e_fermi_finite(self, si2_result: PWResult) -> None:
        """Documented as 0 with fixed occupations; the gate
        here is only that the channel exists and carries a real number."""
        assert np.isfinite(si2_result.e_fermi)

    def test_n_elec_occ_fixed(self, si2_result: PWResult) -> None:
        """Two Si GTH-PBE-q4 atoms supply eight valence electrons."""
        assert si2_result.n_elec_occ == pytest.approx(8, abs=1e-8, rel=0)

    def test_magnetization_zero_when_restricted(self, si2_result: PWResult) -> None:
        """Exactly zero when ``spin_polarized == false``."""
        assert si2_result.n_dn == si2_result.n_elec_occ / 2
        assert not si2_result.scf_occupations
        assert si2_result.magnetization == pytest.approx(0.0, abs=_TOL_MAGNETIZATION)

    def test_entropy_zero_without_smearing(self, si2_result: PWResult) -> None:
        """−TS enters the energy only with metallic smearing
        ; this run has ``smearing = none``."""
        assert si2_result.e_entropy == pytest.approx(0.0, abs=1e-12)


# ── Collinear spin-polarized path driven from Python ─────────────────


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwSpinPolarized:
    """Fixed-spin hydrogen calculations through the public
    Python interface."""

    def test_forces_fixed_pbe_triplet_mesh_polarized_start(self) -> None:
        """Match QE's fully polarized start. The cold-start discrepancy is archived separately."""
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("x", np.array([1.2, 2.8]))
        atoms.insert("y", np.array([1.1, 1.9]))
        atoms.insert("z", np.array([1.0, 1.6]))
        atoms.insert("mass", np.full(2, 1.008))
        atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
        frame["atoms"] = atoms
        frame.box = molpy.Box(molpy.core.Cell.matrix([[4.2, 0.3, 0.2], [0.0, 4.0, 0.1], [0.0, 0.0, 3.8]]))
        pw = PW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")], ecut_ry=6, xc="PBE")
        pw.set_k_points(MonkhorstPack((2, 2, 2), gamma_centered=True))
        pw.set_spin(True, multiplicity=3)
        pw.set_grid((72, 72, 72))
        pw.set_convergence(1e-9)
        pw.set_mixing(0.35)
        pw.set_max_iter(250)
        forces = np.asarray(pw.calc_forces(frame)) * 0.529177210903 / _HARTREE_EV
        result = pw.last_result
        assert result.converged and result.n_kpts == 8
        assert result.magnetization == 2
        assert result.n_dn == 0
        assert not result.scf_occupations
        assert np.isfinite(forces).all()
        # Quantum ESPRESSO 7.6, the same cell, cutoff and mesh.
        assert result.energy_ha == pytest.approx(-0.879446705, abs=1e-5)
        force = np.array([-0.01494621, -0.01012782, -0.008171825])  # [Ha/bohr]
        np.testing.assert_allclose(forces, [force, -force], atol=1e-4, rtol=0)

    @pytest.mark.parametrize(
        "model,width,energy_ha,minority_ref",
        [  # Quantum ESPRESSO 7.6
            ("LSDA", 0.04, -0.431838525, -0.0014124776),
            ("PBE", 0.04, -0.46200181, -4.9909e-05),
            ("PBE", 0.002, -0.44892785, 0.0),
            ("PBEsol", 0.002, -0.440175395, 0.0),
        ],
    )
    def test_mp1_signed_minority_free_energy(
        self, model: str, width: float, energy_ha: float, minority_ref: float
    ) -> None:
        frame = _h_atom_frame()
        for axis, value in zip("xyz", (1.2, 1.1, 1.0), strict=True):
            frame["atoms"][axis][0] = value
        frame.box = molpy.Box(molpy.core.Cell.matrix([[4.21, 0.3, 0.2], [0.0, 4.0, 0.1], [0.0, 0.0, 3.8]]))
        pw = PW(potentials=[GthPseudopotential(1, _GTH_H)], ecut_ry=6, xc=model)
        pw.set_k_points(MonkhorstPack((2, 2, 2), gamma_centered=True))
        pw.set_spin(True, multiplicity=2)
        pw.set_smearing("methfessel_paxton", width_ry=width)
        pw.set_extra_bands(3)
        pw.set_grid((72, 72, 72))
        pw.set_convergence(1e-9)
        pw.set_mixing(0.35)
        pw.set_max_iter(250)
        result = pw.calc_energy(frame)
        assert result.converged
        assert result.energy_ha == pytest.approx(energy_ha, abs=1e-5)
        beta = result.n_dn
        minority = np.asarray(result.scf_occupations).reshape(2, 8, 4)[1]
        assert beta == pytest.approx(minority.sum() / 8, rel=2e-13, abs=0)
        if width == 0.002:
            assert np.all(minority < 0)
            assert 0 < result.e_entropy < 1e-80
        assert not result.final_occupations and not result.final_eigenvalues_ha
        if model == "PBE":
            pw.calc_forces(frame)
            final = pw.last_result
            assert len(final.final_eigenvalues_ha) == len(final.final_occupations) == 64
            assert np.all(np.asarray(final.final_occupations)[32:] < 0)
            pw.calc_forces(frame)
            assert pw.last_result.final_eigenvalues_ha == final.final_eigenvalues_ha
        assert beta < 0
        assert beta == pytest.approx(minority_ref, abs=5e-5)

    @pytest.fixture(scope="class")
    @staticmethod
    def h_atom_result() -> PWResult:
        """Spin-polarized doublet H in the pw-bomd-h cell."""
        frame = _h_atom_frame()
        pw = PW(potentials=[GthPseudopotential(1, _GTH_H)], ecut_ry=_H_ECUT_RY)
        pw.set_convergence(_TOL)
        pw.set_max_iter(_H_MAX_ITER)
        pw.set_mixing(_H_MIX_BETA)
        pw.set_spin(True, multiplicity=_H_MULTIPLICITY)
        pw.build(frame)
        return pw.calc_energy(frame)

    def test_converges(self, h_atom_result: PWResult) -> None:
        assert h_atom_result.converged is True

    def test_energy_finite_and_bound(self, h_atom_result: PWResult) -> None:
        """Total energy [Ry] of a bound H atom is finite and negative."""
        assert np.isfinite(h_atom_result.energy)
        assert h_atom_result.energy < 0.0

    def test_magnetization_is_one_unpaired_electron(self, h_atom_result: PWResult) -> None:
        """Fixed occupations set N↑ − N↓ = multiplicity − 1 exactly
        , i.e. 1 electron for a doublet."""
        assert h_atom_result.magnetization == pytest.approx(_PIN_H_MAGNETIZATION, abs=_TOL_MAGNETIZATION)


# ── Fail-loud boundary: no cell ──────────────────────────────────────


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwFailsLoud:
    """A plane-wave basis is defined by the cell; without one the run today
    silently returns a NaN energy. The binding must refuse instead, naming
    the box."""

    @staticmethod
    def _boxless_case() -> tuple[molpy.Frame, PW]:
        """The Si2 basis with ``frame.box`` left unset. ``max_iter`` is cut
        to 2 so that a binding which does *not* guard fails fast (today it
        runs the SCF anyway and reports a NaN energy)."""
        frame = _si2_frame(_STRETCH, with_box=False)
        pw = _si2_method()
        pw.set_max_iter(2)
        return frame, pw

    def test_fixture_really_has_no_box(self) -> None:
        """Guard on the guard: the degenerate case must be degenerate."""
        frame, _ = self._boxless_case()
        assert frame.box is None

    def test_run_without_box_raises(self) -> None:
        """``calc_energy`` builds when nobody did: each call refuses by itself."""
        frame, pw = self._boxless_case()
        with pytest.raises(RuntimeError, match=r"(?i)box"):
            pw.build(frame)
        with pytest.raises(RuntimeError, match=r"(?i)box"):
            pw.calc_energy(frame)

    def test_forces_without_box_raises(self) -> None:
        frame, pw = self._boxless_case()
        with pytest.raises(RuntimeError, match=r"(?i)box"):
            pw.calc_forces(frame)


# ── PW as an MD force source (plane-wave BOMD) ───────────────────────


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwBomd:
    def test_first_step_moves_atoms_by_the_plane_wave_forces(self) -> None:
        """From rest, one velocity-Verlet step moves each atom by F dt²/2m."""
        from atomiverse import units
        from atomiverse.md import MD
        from atomiverse.md.integrator import VelocityVerlet

        frame = _si2_frame(_STRETCH)
        sim = MD(units="real")
        sim.set_integrator(VelocityVerlet(_BOMD_DT_FS))
        sim.set_evaluator(_si2_bomd_method())
        sim.run(frame, 0)
        start = units.convert(frame, "real")["atoms"]
        x, fx = np.array(start["x"]), np.array(start["fx"])
        assert np.abs(fx).min() > 1
        sim.run(frame, 1)
        # LAMMPS units real: 1 kcal/mol/Å per g/mol is 4.184e-4 Å/fs².
        step = 0.5 * 4.184e-4 * fx / 28.0855 * _BOMD_DT_FS**2
        np.testing.assert_allclose(units.convert(frame, "real")["atoms"]["x"] - x, step, rtol=1e-6)


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestSpectra:
    @pytest.mark.parametrize("width", [np.inf, -np.inf, np.nan, 0.0, -0.05])
    def test_set_broadening_rejects_invalid_dos_width(self, width):
        from atomiverse.pw import Dos

        with pytest.raises(ValueError, match="sigma_ry"):
            Dos().set_broadening(width)

    def test_compute_rejects_odd_electron_count_with_restricted_fixed_occupations(self):
        from atomiverse.pw import Bands, Dos

        method = PW(potentials=[GthPseudopotential(1, _GTH_H)], ecut_ry=5, xc="LSDA")
        bands = Bands()
        bands.set_path([[0, 0, 0]])
        dos = Dos()
        dos.set_k_points(MonkhorstPack((1, 1, 1)))
        for consumer in (bands, dos):
            with pytest.raises(ValueError, match="not closed-shell"):
                consumer.compute(method, _h_atom_frame())

    @pytest.mark.parametrize("spin", [False, True])
    def test_compute_keeps_smeared_scf_when_adding_spectral_bands(self, spin):
        from atomiverse.pw import Bands, BandsResult, Dos, DosResult

        method = _si2_method("LSDA")
        method.set_spin(spin)
        method.set_smearing("fermi_dirac")
        method.set_extra_bands(4)
        frame = _si2_frame(0)
        bands = Bands()
        bands.set_diamond_path(4)
        assert len(bands.kfrac) == 16
        bands.set_path([[0, 0, 0]])
        bands.set_n_bands(8)
        path = bands.compute(method, frame)
        assert isinstance(path, BandsResult)
        assert path.scf_converged
        assert len(path.eigenvalues_ry[0]) == 8
        dos = Dos()
        dos.set_k_points(MonkhorstPack((1, 1, 1)))
        dos.set_n_bands(9)
        result = dos.compute(method, frame)
        assert isinstance(result, DosResult)
        assert result.scf_converged
        assert result.scf_energy_ry == pytest.approx(path.energy_ry, abs=1e-12)
        assert result.nspin == path.nspin == (2 if spin else 1)
        assert len(result.dos) == dos.n_bins
        with pytest.raises(AttributeError):
            result.gap_ry = 1

    def test_compute_gamma_cut_through_folded_silicon_multiplet(self):
        from atomiverse.pw import Bands, UpfPseudopotential

        cell = (1 - np.eye(3)) * _A
        frac = np.array([(np.array(i) + offset) / 2 for i in np.ndindex(2, 2, 2) for offset in (0, 0.25)])
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
        atoms = molpy.Block()
        for key, values in zip("xyz", (frac @ cell).T, strict=True):
            atoms.insert(key, np.ascontiguousarray(values))
        atoms.insert("mass", np.full(16, 28.0855))
        atoms.insert("atomic_number", np.full(16, 14, np.uint32))
        frame["atoms"] = atoms
        upf = Path(__file__).resolve().parents[2] / "tests/data/pw/Si_lda_nc.upf"
        method = PW(potentials=[UpfPseudopotential(str(upf))], ecut_ry=15, xc="LSDA")
        method.set_spin(True)
        method.set_grid([48] * 3)
        method.set_mixing(0.5)
        method.set_convergence(1e-8)
        method.set_max_iter(250)
        method.set_extra_bands(32)
        bands = Bands()
        bands.set_path([[0, 0, 0]])
        bands.set_n_bands(64)
        result = bands.compute(method, frame)
        assert result.scf_converged
        for channel in (result.eigenvalues_ry, result.eigenvalues_beta_ry):
            assert np.shape(channel) == (1, 64)
            # Bands 62–64 belong to the same folded manifold at Γ.
            assert np.ptp(channel[0][61:]) < 2e-9

    def test_compute_accepts_full_majority_with_empty_minority_states(self):
        from atomiverse.pw import Dos

        method = _si2_method("LSDA")
        method.set_spin(True, multiplicity=3)
        dos = Dos()
        dos.set_k_points(MonkhorstPack((1, 1, 1)))
        dos.set_n_bands(5)
        result = dos.compute(method, _si2_frame(_STRETCH))
        assert result.magnetization == pytest.approx(2)
        assert result.gap_ry == pytest.approx(result.e_cbm_ry - result.e_vbm_ry)
        np.testing.assert_allclose(result.dos, np.add(result.dos_alpha, result.dos_beta))

    def test_compute_requires_periodic_frame(self):
        from atomiverse.pw import Bands, Dos

        for consumer in (Bands(), Dos()):
            with pytest.raises(RuntimeError, match="periodic cell"):
                consumer.compute(_si2_method(), _si2_frame(0, with_box=False))


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestDfptPhonon:
    def test_public_controls(self):
        from atomiverse.pw import DfptPhonon, DfptPhononResult

        assert atv.pw.DfptPhonon is DfptPhonon
        assert atv.pw.DfptPhononResult is DfptPhononResult
        calc = DfptPhonon()
        assert (calc.tol, calc.max_iter, calc.mix_beta) == (1e-8, 80, 0.5)
        assert (calc.cg_tol, calc.cg_max_iter) == (1e-10, 200)
        calc.set_convergence(2e-6)
        calc.set_max_iter(45)
        calc.set_mixing(0.7)
        assert (calc.tol, calc.max_iter, calc.mix_beta) == (2e-6, 45, 0.7)
        assert calc.cg_tol == pytest.approx(2e-8)
        calc.set_cg(max_iter=150, tol=3e-9)
        assert (calc.cg_tol, calc.cg_max_iter) == (3e-9, 150)
        with pytest.raises(AttributeError):
            calc.q_frac = [0.5, 0.0, 0.0]

    def test_set_q_checks_before_replacing(self):
        calc = atv.pw.DfptPhonon()
        np.testing.assert_array_equal(calc.q_frac, [0, 0, 0])
        q = (0.13, -0.21, 0.0)
        calc.set_q(q)
        copy = calc.q_frac
        copy[0] = 1.0
        for bad in ((0, 1), (1, 2, 3, 4)):
            with pytest.raises(TypeError):
                calc.set_q(bad)
        for value in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="finite"):
                calc.set_q((0, 0, value))
        np.testing.assert_array_equal(calc.q_frac, q)

    @pytest.mark.parametrize("kind", ["gaussian", "methfessel_paxton", "fermi_dirac"])
    @pytest.mark.parametrize("q", [(0.5, 0, 0), (0, 0, -1e-14)])
    def test_compute_requires_fixed_filling_at_finite_q(self, kind, q):
        pw = _si2_method()
        pw.set_smearing(kind)
        calc = atv.pw.DfptPhonon()
        calc.set_q(q)
        with pytest.raises(ValueError, match="fixed occupations"):
            calc.compute(pw, _si2_frame(0.0))

    @pytest.mark.parametrize("q", [(0, 0, 0), (0.5, 0, 0), (0.13, 0.21, 0)])
    def test_compute_rejects_d2(self, q):
        pw = PW(potentials=_si2_method().potentials, ecut_ry=_ECUT_RY, dispersion=D2())
        calc = atv.pw.DfptPhonon()
        calc.set_q(q)
        with pytest.raises(ValueError, match="D2"):
            calc.compute(pw, _si2_frame(0.0))

    @pytest.mark.parametrize("spin", [False, True])
    def test_compute_rejects_direct_gga(self, spin):
        pw = _si2_method("PBE")
        pw.set_spin(spin)
        calc = atv.pw.DfptPhonon()
        calc.set_q((0.13, 0.21, 0))
        with pytest.raises(ValueError, match="Direct finite-q DFPT requires LDA"):
            calc.compute(pw, _si2_frame(0.0))

    # QE 7.6 pw.x + ph.x, Si_lda_nc.upf, 5.43 Å fcc diamond, fixed SLA VWN,
    # 10/40 Ry, 4 bands, no symmetry, 2³ Γ-centered k, FFT 20³, Si 28.085 u.
    # conv_thr=1e-12, diago_thr_init=1e-13, tr2_ph=1e-14, no ASR or dielectric term.
    # The doubled-cell case uses 6/24 Ry and FFT 16³ on the same primitive
    # mesh, with conv_thr=1e-14, diago_thr_init=1e-15 and tr2_ph=1e-16.
    # si.dyn atom-pair rows, xyz within atom, real + i imaginary, multiplied by
    # 13.605693122994 / 0.529177210903². Optical freq lines in ascending cm⁻¹.
    @pytest.mark.parametrize(
        "index, q, optical",
        [
            (0, (0, 0, 0), [580.024916, 580.024951, 580.025365]),
            (1, (0.5, 0, 0), [404.435745, 446.548791, 446.548821]),
            (2, (0.13, 0.21, 0), [492.794466, 517.752077, 523.456229]),
            (3, (-0.13, -0.21, 0), [492.794466, 517.752077, 523.456229]),
        ],
    )
    def test_compute_fixed_q(self, index, q, optical):
        data = Path(__file__).resolve().parents[2] / "tests/data"
        ref = np.load(data / "reference/pw_dfpt_q.npy")[index]
        upf = atv.pw.UpfPseudopotential(str(data / "pw/Si_lda_nc.upf"))
        folded = index == 1
        pw = atv.pw.PW(potentials=[upf], ecut_ry=6 if folded else 10, xc="LSDA")
        pw.set_grid([32, 16, 16] if folded else [20, 20, 20])
        mesh = (1, 2, 2) if folded else (2, 2, 2)
        pw.set_k_points(atv.pw.MonkhorstPack(mesh, gamma_centered=True, time_reversal=False))
        pw.set_convergence(1e-10)
        pw.set_max_iter(200)
        pw.set_smearing("none")
        calc = atv.pw.DfptPhonon()
        calc.set_mixing(0.7)
        calc.set_q(q)
        frame = _si2_frame(0.0)
        frame.meta["energy"] = 42.0
        result = calc.compute(pw, frame)
        assert result.scf_converged and result.response_converged
        assert result.max_asymmetry <= 1e-3
        assert frame.meta["energy"] == 42.0
        matrix = result.force_constants + 1j * result.force_constants_imag
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(matrix, ref, atol=1e-3, rtol=0)
        np.testing.assert_allclose(result.frequencies[3:], optical, atol=1, rtol=0)
        if index >= 2:
            assert np.max(abs(matrix.imag)) > 0.1
        if index == 0:
            # Final ! total energy / 2 [Ha] on the primitive mesh.
            assert pw.calc_energy(frame).energy_ha == pytest.approx(-7.805172795, abs=1e-5, rel=0)

    def test_compute_opposite_q(self):
        frame = _si2_frame(0.0)
        pw = _si2_method("LSDA")
        pw.set_smearing("none")
        calc = atv.pw.DfptPhonon()
        calc.set_q((0.13, 0.21, 0))
        plus = calc.compute(pw, frame)
        calc.set_q((-0.13, -0.21, 0))
        minus = calc.compute(pw, frame)
        assert plus.scf_converged and minus.scf_converged
        assert plus.response_converged and minus.response_converged
        np.testing.assert_allclose(plus.force_constants, minus.force_constants, atol=1e-5, rtol=0)
        np.testing.assert_allclose(plus.force_constants_imag, -minus.force_constants_imag, atol=1e-5, rtol=0)
        np.testing.assert_allclose(plus.frequencies, minus.frequencies, atol=1e-3, rtol=0)

    def test_compute_reports_stalled_fixed_cg(self):
        pw = _si2_method("LSDA")
        pw.set_smearing("none")
        calc = atv.pw.DfptPhonon()
        calc.set_convergence(1.0)
        calc.set_cg(1, 1e-10)
        assert not calc.compute(pw, _si2_frame(0.0)).response_converged

    @pytest.mark.parametrize(
        "kind, spin, order, message",
        [
            ("methfessel_paxton", False, 4, "mp_order"),
            ("methfessel_paxton", True, 1, "restricted"),
            ("methfessel_paxton", True, 2, "restricted"),
            ("methfessel_paxton", True, 3, "restricted"),
            ("fermi_dirac", False, 1, "fixed occupations"),
            ("gaussian", True, 1, "restricted"),
        ],
    )
    def test_compute_rejects_unsupported_smearing(self, kind, spin, order, message):
        from atomiverse.pw import DfptPhonon

        pw = _si2_method()
        pw.set_smearing(kind, order=order)
        pw.set_spin(spin)
        with pytest.raises(ValueError, match=message):
            DfptPhonon().compute(pw, _si2_frame(0.0))

    @pytest.mark.parametrize("kind", ["gaussian", "methfessel_paxton"])
    @pytest.mark.parametrize("q", [(0, 0, 0), (1e-15, -9e-15, 1e-15)])
    def test_compute_restricted_smearing(self, kind, q):
        from atomiverse.pw import DfptPhonon

        pw = _si2_method("LSDA")
        pw.set_smearing(kind, width_ry=0.15)
        pw.set_extra_bands(12)
        calc = DfptPhonon()
        calc.set_q(q)
        result = calc.compute(pw, _si2_frame(0.0))
        assert result.scf_converged and result.response_converged
        assert np.isfinite(result.frequencies).all()
        np.testing.assert_array_equal(result.force_constants, result.force_constants.T)

    @pytest.mark.parametrize("order", [2, 3])
    @pytest.mark.parametrize("bands", [16, 20])
    def test_compute_higher_order_signed_response(self, order, bands):
        # QE 7.6 PW + PH, Si2 (5.43 Å), Slater + VWN, 40 Ry density,
        # no symmetry, no ASR, 28.085 u, conv_thr=1e-14, tr2_ph=1e-18.
        # Select ngauss after set_occupations in both input and restart
        # (the stock MP spelling selects 1). First Cartesian matrix in
        # fildyn, Ry/bohr² to eV/Å², then all signed cm⁻¹ frequencies.
        data = Path(__file__).resolve().parents[2] / "tests/data"
        # The smaller block exercises a stalled frozen-band expansion.
        expected = np.load(data / "reference/pw_dfpt_mp.npy").reshape(2, 2, 7, 6)[(16, 20).index(bands), order - 2]
        si = atv.pw.UpfPseudopotential(str(data / "pw/Si_lda_nc.upf"))
        pw = atv.pw.PW(potentials=[si], ecut_ry=10, xc="LSDA")
        pw.set_grid([20] * 3)
        pw.set_k_points(atv.pw.MonkhorstPack((2, 2, 2), gamma_centered=True, time_reversal=False))
        pw.set_smearing("methfessel_paxton", width_ry=0.15, order=order)
        pw.set_extra_bands(bands - 4)
        pw.set_convergence(1e-11)
        pw.set_max_iter(200)
        phonon = atv.pw.DfptPhonon()
        phonon.set_mixing(0.7)
        phonon.set_convergence(1e-9)
        phonon.set_cg(max_iter=200, tol=1e-11)
        result = phonon.compute(pw, _si2_frame(0.0))
        assert result.scf_converged and result.response_converged
        matrix = result.force_constants + 1j * result.force_constants_imag
        np.testing.assert_allclose(matrix, expected[:6], atol=1e-3, rtol=0)
        np.testing.assert_allclose(result.frequencies, expected[6], atol=1, rtol=0)

    def test_compute_requires_box(self):
        from atomiverse.pw import DfptPhonon

        with pytest.raises(RuntimeError, match=r"(?i)box"):
            DfptPhonon().compute(_si2_method(), _si2_frame(0.0, with_box=False))

    def test_compute_owns_arrays_and_preserves_frame(self):
        from atomiverse.pw import DfptPhonon, DfptPhononResult

        frame = _si2_frame(0.0)
        frame.meta["energy"] = 42.0
        x = np.asarray(frame["atoms"]["x"]).copy()
        pw = _si2_method("LSDA")
        pw.set_smearing("none")
        result = DfptPhonon().compute(pw, frame)
        assert isinstance(result, DfptPhononResult)
        assert result.n_atoms == 2 and result.scf_converged and result.response_converged
        assert np.isfinite(result.max_asymmetry)
        assert frame.meta["energy"] == 42.0
        np.testing.assert_array_equal(frame["atoms"]["x"], x)
        np.testing.assert_array_equal(result.force_constants_imag, 0.0)
        for name, shape in (("frequencies", (6,)), ("force_constants", (6, 6)), ("force_constants_imag", (6, 6))):
            array = getattr(result, name)
            assert array.shape == shape and array.flags.c_contiguous
            array.fill(np.nan)
            assert np.isfinite(getattr(result, name)).all()
            with pytest.raises(AttributeError):
                setattr(result, name, array)


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestBerryPolarization:
    @pytest.fixture(params=[False, True])
    def silicon_method(self, request):
        path = Path(__file__).resolve().parents[2] / "tests/data/pw/Si_lda_nc.upf"
        method = atv.pw.PW(potentials=[atv.pw.UpfPseudopotential(str(path))], ecut_ry=15, xc="LSDA")
        method.set_grid([24] * 3)
        method.set_spin(request.param, 1)
        method.set_mixing(0.3)
        method.set_max_iter(100)
        method.set_convergence(1e-6)
        return method

    def test_compute_displacement_matches_berry_phases(self, silicon_method):
        # QE 7.6 pw.x, Si_lda_nc.upf, SLA VWN 15/60 Ry, fixed occupations,
        # 24³ grid, full unshifted 2³ SCF, conv_thr=1e-10, diago_thr_init=1e-12.
        # ! total energy (Ry), then lberry NSCF with nppstr=5 for each axis.
        # Electronic Phase changes by (0, 0, -0.04000), TOTAL PHASE by zero.
        method = silicon_method
        method.set_k_points(atv.pw.MonkhorstPack((2, 2, 2), gamma_centered=True, time_reversal=False))
        berry = atv.pw.BerryPolarization()
        berry.set_strings(2, 4)
        initial = berry.compute(method, _si2_frame(0))
        displaced = berry.compute(method, _si2_frame(0, a3=0.01))
        for result, energy in ((initial, -15.67138397), (displaced, -15.67045074)):
            assert result.scf_converged and all(result.computed)
            assert abs(result.energy_ry - energy) / 2 <= 1e-5
        quantum = 1 if method.spin_polarized else 2
        for field, expected in (("p_el_frac", [0, 0, -0.04]), ("p_frac", [0, 0, 0])):
            error = np.asarray(getattr(displaced, field)) - getattr(initial, field) - expected
            np.testing.assert_allclose(error - quantum * np.rint(error / quantum), 0, atol=1e-4)

    @pytest.mark.parametrize("length", [2, 3])
    def test_compute_empty_minority_for_centered_hydrogen(self, length):
        # Inversion about the proton centers the occupied 1s orbital there.
        method = atv.pw.PW(potentials=[GthPseudopotential(1, _GTH_H)], ecut_ry=_H_ECUT_RY)
        method.set_spin(True, multiplicity=2)
        method.set_mixing(_H_MIX_BETA)
        method.set_max_iter(_H_MAX_ITER)
        berry = atv.pw.BerryPolarization()
        berry.set_strings(1, length)
        berry.set_directions([True, False, False])
        result = berry.compute(method, _h_atom_frame())
        assert result.scf_converged
        assert abs(result.p_frac[0]) <= 1e-6

    def test_compute_rejects_odd_electron_restricted_cell(self):
        method = PW(potentials=[GthPseudopotential(1, _GTH_H)], ecut_ry=_H_ECUT_RY)
        with pytest.raises(ValueError, match="not closed-shell"):
            BerryPolarization().compute(method, _h_atom_frame())

    def test_compute_owns_selected_results_and_preserves_frame(self):
        frame = _si2_frame(0.0, a3=0.02)
        frame.meta["energy"] = 42.0
        before = np.array(frame["atoms"]["x"]).copy()
        berry = BerryPolarization()
        berry.set_directions([False, False, True])
        berry.set_strings(k_perp=1, k_string=4)
        result = berry.compute(_si2_method("LSDA"), frame)
        del berry
        assert isinstance(result, BerryPolarizationResult)
        assert result.scf_converged and np.isfinite(result.energy_ry)
        assert list(result.computed) == [False, False, True]
        assert result.p_ion_frac == pytest.approx([1.0, 1.0, 1.08])
        for values in (result.phase_el, result.p_el_frac, result.p_frac):
            assert list(values[:2]) == [0.0, 0.0]
        assert result.dipole_e_ang == pytest.approx(np.array([_A / 2, _A / 2, 0]) * result.p_frac[2])
        assert frame.meta["energy"] == 42.0
        np.testing.assert_array_equal(frame["atoms"]["x"], before)
        with pytest.raises(AttributeError):
            result.energy_ry = 0.0

    @pytest.mark.parametrize("spin", [False, True])
    def test_compute_rejects_undersized_scf_basis(self, spin):
        method = PW(potentials=[GthPseudopotential(14, _GTH_SI)], ecut_ry=0.2, xc="LSDA")
        method.set_k_points(MonkhorstPack((2, 2, 2), gamma_centered=True))
        method.set_spin(spin)
        with pytest.raises(ValueError, match=r"too few plane waves.*increase ecut_ry"):
            BerryPolarization().compute(method, _si2_frame(0.0))

    def test_compute_rejects_fixed_occupation_band_overlap(self, silicon_method):
        # QE 7.6, fixed occupations, six bands: VBM 14.8209 eV, CBM 8.7278 eV.
        frame = _si2_frame(0.0)
        cell = 2.85 * np.diag([1.0, 1.04, 1.09])
        frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
        for axis, value in zip("xyz", cell @ [0.46, 0.48, 0.49], strict=True):
            frame["atoms"][axis][1] = value
        method = silicon_method
        method.set_k_points(MonkhorstPack((2, 2, 2), gamma_centered=True))
        with pytest.raises(ValueError, match="band gap"):
            BerryPolarization().compute(method, frame)

    def test_compute_refuses_missing_cell_and_smearing(self):
        method = _si2_method()
        berry = BerryPolarization()
        with pytest.raises(RuntimeError, match="periodic cell"):
            berry.compute(method, _si2_frame(0.0, with_box=False))
        method.set_smearing("gaussian")
        with pytest.raises(ValueError, match="smearing"):
            berry.compute(method, _si2_frame(0.0))


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPeriodicWannier:
    def test_parameters_and_cartesian_trials(self):
        mlwf = PeriodicWannier()
        assert (mlwf.k_points.mesh, mlwf.max_iter, mlwf.tol, mlwf.step) == ([2, 2, 2], 200, 1e-8, 0.5)
        assert mlwf.projection == (1.0, [])
        trials = [[0.4, -0.3, 0.2], [-1.5, 0.0, 1.0]]
        mlwf.set_projection(0.8, centers=trials)
        alpha, centers = mlwf.projection
        assert alpha == 0.8
        np.testing.assert_array_equal(centers, trials)
        mlwf.set_projection(None)
        assert mlwf.projection is None
        mlwf.set_k_points(MonkhorstPack((3, 2, 4), time_reversal=False))
        mlwf.set_max_iter(15)
        mlwf.set_convergence(1e-7)
        mlwf.set_step(0.15)
        assert (mlwf.k_points.mesh, mlwf.max_iter, mlwf.tol, mlwf.step) == ([3, 2, 4], 15, 1e-7, 0.15)

    def test_set_projection_rejects_centers_without_gaussians(self):
        with pytest.raises(ValueError, match="alpha_ang"):
            PeriodicWannier().set_projection(None, centers=[[0.0, 0.0, 0.0]])

    def test_compute_preserves_frame_and_owns_read_only_results(self):
        frame = _si2_frame(0.0)
        frame.meta["energy"] = 42.0
        before = np.asarray(frame["atoms"]["x"]).copy()
        mlwf = PeriodicWannier()
        mlwf.set_max_iter(0)
        result = mlwf.compute(_si2_method("LSDA"), frame)
        assert frame.meta["energy"] == 42.0
        np.testing.assert_array_equal(frame["atoms"]["x"], before)
        mlwf.set_projection(None)
        identity = mlwf.compute(_si2_method("LSDA"), frame)
        del mlwf, frame
        assert isinstance(result, PeriodicWannierResult)
        assert result.n_wann == 4 and result.iterations == 0
        assert np.shape(result.centers) == (4, 3)
        assert len(result.spreads) == 4
        assert result.spin == [] and result.n_wann_up == result.n_wann_dn == 0
        assert result.invariant_spread > 0
        assert result.invariant_spread == pytest.approx(identity.invariant_spread, rel=1e-12)
        assert result.scf_iterations > 0
        for name in (
            "centers",
            "spreads",
            "total_spread",
            "total_spread_initial",
            "invariant_spread",
            "scf_iterations",
            "iterations",
            "converged",
            "scf_converged",
            "energy_ry",
            "n_wann",
        ):
            with pytest.raises(AttributeError):
                setattr(result, name, getattr(result, name))

    def test_compute_includes_d2_energy_shift(self):
        frame = _si2_frame(0.0)
        mlwf = PeriodicWannier()
        mlwf.set_max_iter(0)
        plain = _si2_method()
        corrected = PW(potentials=plain.potentials, ecut_ry=plain.ecut_ry, xc="PBE", dispersion=D2())
        corrected.set_convergence(plain.tol)
        corrected.set_max_iter(plain.max_iter)
        shift = mlwf.compute(corrected, frame).energy_ry - mlwf.compute(plain, frame).energy_ry
        expected = corrected.calc_energy(frame).energy - plain.calc_energy(frame).energy
        assert expected < 0
        assert shift == pytest.approx(expected, rel=1e-9)

    def test_compute_rejects_invalid_inputs(self):
        method, frame = _si2_method(), _si2_frame(0.0)
        duplicate = PeriodicWannier()
        duplicate.set_projection(centers=[[0.0, 0.0, 0.0]] * 4)
        with pytest.raises(ValueError, match="rank-deficient"):
            duplicate.compute(method, frame)
        mlwf = PeriodicWannier()
        with pytest.raises(RuntimeError, match="periodic cell"):
            mlwf.compute(method, _si2_frame(0.0, with_box=False))
        method.set_spin(True)
        with pytest.raises(ValueError, match="restricted PW"):
            mlwf.compute(method, frame)
        method.set_spin(False)
        method.set_smearing("gaussian")
        with pytest.raises(ValueError, match="smearing"):
            mlwf.compute(method, frame)
        method.set_smearing("none")
        ts = PW(potentials=method.potentials, ecut_ry=_ECUT_RY, xc="PBE", dispersion=TS())
        with pytest.raises(ValueError, match="TS dispersion"):
            mlwf.compute(ts, frame)
        with pytest.raises(ValueError, match="k mesh"):
            mlwf.set_k_points(MonkhorstPack((2, 0, 2), time_reversal=False))
        with pytest.raises(ValueError, match="time_reversal"):
            mlwf.set_k_points(MonkhorstPack((2, 2, 2)))


@pytest.mark.skipif(not _HAS_PW, reason="extension built without ATV_BUILD_PW")
class TestPwMeshOffsets:
    def test_constructor_rejects_conflicts_and_bad_flags(self):
        with pytest.raises(ValueError, match="gamma_centered"):
            MonkhorstPack(gamma_centered=True, offsets=(0, 0, 0))
        with pytest.raises(ValueError, match="offsets"):
            MonkhorstPack(offsets=(0, -1, 1))
        with pytest.raises(TypeError):
            MonkhorstPack(offsets=(1, 0))
        with pytest.raises(TypeError):
            MonkhorstPack((2, 2, 3), False, True, (1, 0, 1))
        assert MonkhorstPack().offsets is None

    def test_sample_returns_copies_of_folded_fractions_and_weights(self):
        mesh = atv.pw.MonkhorstPack((2, 2, 3), offsets=(1, 0, 1))
        assert mesh.offsets == [1, 0, 1]
        with pytest.raises(AttributeError):
            mesh.offsets = (0, 0, 0)
        points, weights = mesh.sample()
        assert np.shape(points) == (6, 3)
        assert np.shape(weights) == (6,)
        np.testing.assert_allclose(points[0], (0.25, 0, 1 / 6), rtol=0, atol=1e-12)
        assert weights[0] == pytest.approx(1 / 6, abs=1e-12)
        points.clear()
        weights.clear()
        copied_points, copied_weights = mesh.sample()
        assert len(copied_points) == len(copied_weights) == 6

    def test_calc_forces_with_independent_offsets(self):
        frame = _si2_frame(_STRETCH)
        method = _si2_method()
        method.set_k_points(atv.pw.MonkhorstPack((2, 2, 3), offsets=(1, 0, 1)))
        assert method.k_points.offsets == [1, 0, 1]
        forces = method.calc_forces(frame)
        assert forces.shape == (2, 3)
        assert method.last_result.converged
        assert method.last_result.n_kpts == 6
        assert frame.meta["energy"] == pytest.approx(method.last_result.energy_ha * _HARTREE_EV)
        stress = method.calc_stress(frame)
        assert stress.shape == (6,)
        np.testing.assert_allclose(frame.meta["stress"], stress * frame.box.volume())
