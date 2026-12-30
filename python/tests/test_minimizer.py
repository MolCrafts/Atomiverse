"""Structural tests for the typed CPU Minimize Python surface.

The first five cases pin the driver skeleton on LBFGS — construction,
phase validation, device refusal, and the shape of a run's result.
Everything below the ``py-minimize-full`` banner covers the rest of the
claimed CPU minimize domain:

* ``CG`` and ``FIRE`` as alternative optimizers, judged by the SAME
  ``ForceConverged`` criterion the LBFGS path uses (the C++ contract: an
  optimizer publishes metrics, a criterion judges them).
* the four variable-cell relaxers plus ``PressureConverged`` /
  ``StressConverged``.
* ``Minimize.set_evaluator`` accepts every component type
  ``MD.set_evaluator`` accepts, because both facades read ONE dispatch
  table.
* the late-setter contract already pinned for MD
  (``test_md.py::TestMdLateSetters``): reconfiguring a driver after its
  first ``run()`` fails loud, while re-running the same configuration
  stays legal.

New names are imported INSIDE the test bodies (the discipline
``test_md.py`` documents for ``TestCoulombPme`` / ``TestXyzRecorder``):
until the bindings land the import IS the failure and the five
pre-existing cases still collect and pass.

Physical parameters are the Ar LJ set used throughout this suite
(eps = 0.0104 eV, sigma = 3.4 A, r_c = 2.5 sigma) — no new reference
values are introduced. The invariants come from the matching C++
regressions, cited per case.
"""

from __future__ import annotations

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless
from _precision import tolerance
from atomiverse._binding import _cpp

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as atv
from atomiverse.minimizer import LBFGS, CGFormula, ForceConverged, LineSearchMode, Minimize, MinimizeResult
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.bond import Harmonic as BondHarmonic
from atomiverse.potentials.pair import CoulCut, LJCut


def make_minimize() -> Minimize:
    opt = Minimize()
    opt.add_criterion(
        ForceConverged(
            ftol=0.05,
            rms_ftol=0.03,
            max_dtol=0.002,
            rms_dtol=0.001,
            etol=1e-5,
        )
    )
    opt.set_optimizer(LBFGS(memory=5, alpha0=0.01, max_ls=10))
    opt.set_neighbor(NeighborList(8.5, 0.3))
    opt.set_evaluator(LJCut(0.0104, 3.4, 8.5))
    return opt


def test_typed_composition_builds() -> None:
    opt = make_minimize()
    opt.build()
    assert "built" in repr(opt)


def test_wrong_phase_fails_before_build() -> None:
    with pytest.raises(ValueError, match="Unknown minimizer phase"):
        Minimize().on("md.force")


def test_cuda_device_follows_the_built_backend() -> None:
    """A CUDA extension selects the native CUDA Minimize; a CPU-only one
    refuses ``device="cuda"`` loudly instead of silently running on CPU."""
    if hasattr(_cpp, "_CudaMinimize"):
        assert Minimize(device="cuda").device == "cuda"
    else:
        with pytest.raises(ValueError, match=r"(?i)gpu|cuda"):
            Minimize(device="cuda")


def test_run_returns_control_result_and_mutates_same_frame(argon_frame: object) -> None:
    opt = make_minimize()
    result = opt.run(argon_frame, 1)
    assert isinstance(result, MinimizeResult)
    assert result.iterations == 1
    assert isinstance(result.converged, bool)
    assert isinstance(result.stop_reason, str)


# ═══════════════════════════════════════════════════════════════════
# py-minimize-full: CG / FIRE / cell relax / shared evaluator dispatch
# ═══════════════════════════════════════════════════════════════════

# ── Ar LJ parameters, shared by every case below ────────────────────
#
# eps = 0.0104 eV, sigma = 3.4 A, r_c = 2.5 sigma.

_EPS: float = 0.0104  # [eV]
_SIGMA: float = 3.4  # [A]
_CUTOFF: float = 8.5  # [A] = 2.5 sigma
_SKIN: float = 0.3  # [A]
_MASS_AR: float = 39.948  # [amu]
_Z_AR: int = 18

#: HARD-CODED GOLDEN — analytic minimum of the 12-6 Lennard-Jones pair
#: potential, r* = 2^(1/6) sigma. Not measured here.
_R_STAR: float = 2.0 ** (1.0 / 6.0) * _SIGMA  # 3.816371 A

#: Isolation cell for the dimer cases: 40 A.
_DIMER_BOX: float = 40.0  # [A]

#: Geometry tolerance on r*
#: (`std::fabs(r - r_star) < 0.01`).
_R_TOL: float = 0.01  # [A]


def _dimer_frame(separation: float, box_length: float = _DIMER_BOX) -> molpy.Frame:
    """Two Ar atoms *separation* A apart along x in a cubic cell.

    Column set matches the conftest Ar fixture (x/y/z/mass/atomic_number):
    the driver materializes forces itself and geometry optimization needs
    no velocities.

    @param separation: Initial interatomic distance [A].
    @param box_length: Cubic cell edge [A].
    @return A two-atom molpy.Frame.
    """
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, separation], dtype=np.float64))
    atoms.insert("y", np.zeros(2, dtype=np.float64))
    atoms.insert("z", np.zeros(2, dtype=np.float64))
    atoms.insert("mass", np.full(2, _MASS_AR, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, _Z_AR, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(box_length)
    return frame


def _separation(frame: molpy.Frame) -> float:
    """Distance between the two atoms of a dimer frame [A].

    Plain Euclidean, no minimum image: the dimer sits at ~4 A inside a
    40 A cell, so the direct distance IS the nearest image.

    @param frame: Two-atom molpy.Frame.
    @return Interatomic distance [A].
    """
    atoms = frame["atoms"]
    delta = np.array(
        [
            float(np.asarray(atoms[key], dtype=np.float64)[1]) - float(np.asarray(atoms[key], dtype=np.float64)[0])
            for key in ("x", "y", "z")
        ],
        dtype=np.float64,
    )
    return float(np.linalg.norm(delta))


def _lj_dimer_minimize(optimizer: object, criterion: object) -> Minimize:
    """Ar LJ minimizer carrying *optimizer* and *criterion*.

    @param optimizer: Component for ``set_optimizer``.
    @param criterion: Component for ``add_criterion``.
    @return An unbuilt Minimize ready to ``run``.
    """
    opt = Minimize()
    opt.set_optimizer(optimizer)
    opt.add_criterion(criterion)
    opt.set_neighbor(NeighborList(_CUTOFF, _SKIN))
    opt.set_evaluator(LJCut(_EPS, _SIGMA, _CUTOFF))
    return opt


# ── CG and FIRE reach the analytic LJ minimum ───────────────


@pytest.mark.parametrize("replace_fixed", [False, True])
def test_cg_minimizes_dimer_to_rmin(replace_fixed: bool) -> None:
    """Polak-Ribiere+ CG drives a stretched Ar dimer onto r* = 2^(1/6) sigma.

    Start at 1.2 r*, |r - r*| < 0.01 A, and the run must stop because the
    criterion said so — ``force_converged`` — not because the iteration
    budget ran out. CG's convergence tolerances are NOT its constructor's
    business (cpu/minimize/cg.h:53-56): they live on ForceConverged, which
    is exactly what makes CG and LBFGS interchangeable here.
    """
    from atomiverse.minimizer import CG

    frame = _dimer_frame(1.2 * _R_STAR)
    opt = _lj_dimer_minimize(
        CG(formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed) if replace_fixed else CG(),
        ForceConverged(ftol=0.01, rms_ftol=0.005, max_dtol=0.05, rms_dtol=0.02, etol=1e-6),
    )
    if replace_fixed:
        opt.set_optimizer(CG())
    result = opt.run(frame, 200)

    assert abs(_separation(frame) - _R_STAR) < _R_TOL, (
        f"CG stopped at r = {_separation(frame)!r} A, not the analytic minimum r* = {_R_STAR!r} A"
    )
    assert result.converged
    assert "force_converged" in result.stop_reason


def _stationary_dimer(device: str, criterion: ForceConverged) -> tuple[Minimize, molpy.Frame]:
    """A dimer whose bond pulls as hard as its LJ term pushes."""
    frame = _dimer_frame(1.0, 20.0)
    frame.meta["units_style"] = "metal"
    frame["atoms"].insert("type_id", np.ones(2, dtype=np.uint32))
    bonds = molpy.Block()
    for key, index in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([index], dtype=np.uint32))
    frame["bonds"] = bonds
    opt = Minimize(device=device, units="metal")
    opt.set_optimizer(LBFGS(memory=5, alpha0=1.0, max_ls=40))
    opt.add_criterion(criterion)
    opt.set_neighbor(NeighborList(1.5, 0.3))
    opt.set_evaluator(LJCut(1.0, (19 / 40) ** (1 / 6), 1.5, s12=1.0))
    opt.set_evaluator(BondHarmonic([57 / 200], [2.0]))
    return opt, frame


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMinimize") else ["cpu"])
def test_lbfgs_keeps_stationary_dimer_at_roundoff(device) -> None:
    """A dimer at its exact minimum stays there."""
    # The LJ terms at r = 1 cancel the pull of the bond: their magnitudes set
    # what a rounded force and energy can resolve.
    s6 = 19 / 40
    force_bound = tolerance(device, 1e-9, 24 * s6 * (2 * s6 + 1) + 57 / 100)
    energy_terms = 4 * s6 * (s6 + 1) + 57 / 200
    etol = tolerance(device, 1e-13, energy_terms)
    opt, frame = _stationary_dimer(device, ForceConverged(force_bound, force_bound, 1e-9, 1e-9, etol))

    result = opt.run(frame, 250)
    assert result.converged and result.stop_reason == "force_converged"
    assert result.iterations == 2
    assert abs(frame.meta["energy"] + 0.5526520394549912) <= tolerance(device, 1e-12, energy_terms)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"][axis], [0, int(axis == "x")])
        force = np.asarray(frame["atoms"]["f" + axis])
        assert np.isfinite(force).all() and np.max(np.abs(force)) <= force_bound


def test_rejected_fixed_cg_keeps_lbfgs_dispatchable() -> None:
    """A refused registration must leave the launcher payload unchanged."""
    from atomiverse.minimizer import CG

    opt = _lj_dimer_minimize(LBFGS(), ForceConverged())
    with pytest.raises(ValueError, match="set_optimizer already configured"):
        opt.set_optimizer(CG(formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed))
    assert opt.run(_dimer_frame(1.2 * _R_STAR), 1).iterations == 1


if hasattr(_cpp, "_CudaMinimize"):

    @pytest.mark.parametrize("optimizer", [LBFGS, atv.minimizer.CG])
    def test_cuda_search_relaxes_lj_like_cpu(optimizer) -> None:
        """The default search reaches the same dimer on both devices."""
        frames = {device: _dimer_frame(1.2 * _R_STAR) for device in ("cpu", "cuda")}
        for device, frame in frames.items():
            opt = Minimize(device=device)
            opt.set_optimizer(optimizer())
            opt.set_neighbor(NeighborList(8.5))
            opt.set_evaluator(LJCut(0.0103, 3.4, 8.5))
            opt.add_criterion(ForceConverged(1e-4, 1e-4, 1e-2, 1e-2, 1e-3))
            assert opt.run(frame, 200).converged
        for axis in "xyz":
            np.testing.assert_allclose(frames["cuda"]["atoms"][axis], frames["cpu"]["atoms"][axis], atol=1e-2)

    def test_cuda_optimizer_registration() -> None:
        from atomiverse.minimizer import SteepestDescent

        opt = Minimize(device="cuda")
        with pytest.raises(ValueError, match="same device"):
            opt.set_evaluator(CoulCut(3))
        opt.set_optimizer(SteepestDescent())
        with pytest.raises(ValueError, match="set_optimizer already configured"):
            opt.set_optimizer(atv.minimizer.CG(formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed))

    @pytest.mark.parametrize("optimizer_first", [True, False])
    @pytest.mark.parametrize(
        "optimizer",
        [
            atv.minimizer.CG(formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed),
            atv.minimizer.FIRE(),
            atv.minimizer.JointIsotropicRelax(),
        ],
    )
    def test_cuda_lj_requires_lbfgs(optimizer_first, optimizer) -> None:
        opt = Minimize(device="cuda")
        pair = LJCut(1, 1, 3)
        if optimizer_first:
            opt.set_optimizer(optimizer)
            with pytest.raises(ValueError, match="requires LBFGS"):
                opt.set_evaluator(pair)
        else:
            opt.set_evaluator(pair)
            with pytest.raises(ValueError, match="requires LBFGS"):
                opt.set_optimizer(optimizer)
            opt.set_optimizer(LBFGS())

    def test_cuda_joint_rejection_preserves_state():
        opt = Minimize(device="cuda", units="lj")
        with pytest.raises(ValueError, match="atom_step"):
            opt.set_optimizer(atv.minimizer.JointIsotropicRelax(atom_step=0))
        opt.set_optimizer(atv.minimizer.JointIsotropicRelax())
        opt.set_evaluator(BondHarmonic([2], [2.25]))
        frame = _periodic_bond()
        frame["atoms"].insert("fixed", np.array([1, 0], dtype=np.int32))
        with pytest.raises(RuntimeError, match=r"atoms\.fixed"):
            opt.run(frame, 1)
        np.testing.assert_array_equal(frame["atoms"]["x"], [0, 14])
        np.testing.assert_array_equal(frame.box.matrix, 16 * np.eye(3))

    def test_cuda_cell_registration() -> None:
        opt = Minimize(device="cuda")
        opt.add_criterion(atv.minimizer.PressureConverged())
        opt.set_optimizer(LBFGS())
        opt.set_evaluator(BondHarmonic([2], [2.25]))
        with pytest.raises(ValueError, match="cell optimizer"):
            opt.run(_periodic_bond(), 1)
        opt = Minimize(device="cuda")
        with pytest.raises(ValueError, match="at least one axis"):
            opt.add_criterion(atv.minimizer.StressConverged(check_x=False, check_y=False, check_z=False))
        opt.add_criterion(atv.minimizer.StressConverged())
        with pytest.raises(ValueError, match="at least one axis"):
            opt.set_optimizer(atv.minimizer.AnisotropicCellRelax(relax_x=False, relax_y=False, relax_z=False))


def _periodic_bond(axis="x") -> molpy.Frame:
    frame = _dimer_frame(0, 16)
    np.asarray(frame["atoms"][axis])[1] = 14
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMinimize") else ["cpu"])
@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("relax", [False, True])
@pytest.mark.parametrize("check", [False, True])
def test_anisotropic_periodic_bond(device, axis, relax, check):
    """The 2 Å minimum image gives axial virial 2 and uncapped strain 1/16."""
    frame = _periodic_bond(axis)
    opt = Minimize(device=device, units="lj")
    opt.set_optimizer(
        atv.minimizer.AnisotropicCellRelax(alpha0=256, max_scale=0.125, bulk_mod=2, **{f"relax_{axis}": relax})
    )
    opt.set_evaluator(BondHarmonic([2.0], [2.25]))
    opt.add_criterion(atv.minimizer.StressConverged(stol=1e-12, **{f"check_{axis}": check}))
    result = opt.run(frame, 1)
    edges = [16] * 3
    virial = [0.0] * 6
    index = "xyz".index(axis)
    edges[index] = 17 if relax else 16
    virial[index] = 1.0625 if relax else 2
    np.testing.assert_array_equal(frame.box.lengths, edges)
    np.testing.assert_array_equal(frame.meta["stress"], virial)
    assert result.converged is (not check)
    assert result.iterations == 1


if hasattr(_cpp, "_CudaMinimize") and hasattr(_cpp, "_CudaAM1"):

    @pytest.mark.parametrize("method", ["AM1", "RM1", "MNDO", "PM3"])
    @pytest.mark.parametrize("optimizer_first", [True, False])
    @pytest.mark.parametrize(
        "optimizer",
        [
            atv.minimizer.CG(formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed),
            atv.minimizer.FIRE(),
            atv.minimizer.AnisotropicCellRelax(),
            atv.minimizer.JointIsotropicRelax(),
            LBFGS(),
        ],
    )
    def test_cuda_rejects_electronic_evaluators(method, optimizer_first, optimizer) -> None:
        from atomiverse.minimizer import SteepestDescent

        opt = Minimize(device="cuda")
        electronic = getattr(atv.semiempirical, method)(device="cuda")
        if optimizer_first:
            opt.set_optimizer(optimizer)
            with pytest.raises(ValueError, match="CUDA FIRE and fixed-step CG require harmonic"):
                opt.set_evaluator(electronic)
            opt.set_evaluator(BondHarmonic([0.25], [8.0]))
        else:
            opt.set_evaluator(electronic)
            with pytest.raises(ValueError, match="CUDA FIRE and fixed-step CG require harmonic"):
                opt.set_optimizer(optimizer)
            opt.set_optimizer(SteepestDescent())
        opt.build()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMinimize") else ["cpu"])
@pytest.mark.parametrize(
    "alpha, initial, expected",
    [
        (0.25, 1.0, [1.0, 0.75, 0.421875]),
        (1.0, 1.0, [1.0, 0.0]),
        (1.0, 0.0, [0.0, 0.0]),
        (3.0, 1.0, [1.0, -2.0, 4.0]),
    ],
)
def test_cg_fixed_steps_and_fresh_history(device, alpha, initial, expected) -> None:
    """Each endpoint feels -u at separation 8 + 2u. Repeat the first step."""
    from atomiverse.minimizer import CG

    assert atv.minimizer.CG is CG
    opt = Minimize(device=device, units="metal")
    opt.set_optimizer(CG(alpha, formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed))
    opt.set_evaluator(BondHarmonic([0.25], [8.0]))
    frame = _dimer_frame(8 + 2 * initial, 40)
    # Keep both endpoints inside the box even on the uphill restart.
    np.asarray(frame["atoms"]["x"])[:] += 16 - initial
    frame.meta["units_style"] = "metal"
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    first_step = None
    for budget in [*range(len(expected)), 1]:
        sample = frame.copy()
        assert opt.run(sample, budget).iterations == budget
        if device == "cpu":
            assert _separation(sample) / 2 - 4 == expected[budget]
        else:
            # Mixed CUDA computes the bond force in FP32. The FP64 replay
            # separately checks every coordinate at full precision.
            x = np.asarray(sample["atoms"]["x"])
            offset = 4 + expected[budget]
            np.testing.assert_array_equal(x.astype(np.float32), [20 - offset, 20 + offset])
            if budget == 1:
                if first_step is None:
                    first_step = x.copy()
                else:
                    np.testing.assert_array_equal(x, first_step)

    with pytest.raises(RuntimeError, match="already run"):
        opt.set_optimizer(CG(alpha, formula=CGFormula.fletcher_reeves, line_search=LineSearchMode.fixed))
    with pytest.raises(RuntimeError, match="already run"):
        opt.set_evaluator(BondHarmonic([0.25], [8.0]))

    if device == "cpu" and alpha == 0.25:
        control = Minimize(device="cpu", units="metal")
        control.set_optimizer(CG(alpha))
        control.set_evaluator(BondHarmonic([0.25], [8.0]))
        control.run(frame, 2)
        assert _separation(frame) / 2 - 4 != expected[2]


def test_fire_minimizes_dimer_to_rmin() -> None:
    """FIRE reaches the same analytic minimum from further out.

    ``dt0`` / ``dt_max`` are the LJ retune the C++ regression mandates: ASE's FIRE-1.0
    defaults assume O(1) eV/A forces, while the Ar dimer residual is
    ~1e-2 eV/A, so the pseudo-time scale is grown to keep the steps
    useful. Start at 1.5 r*, budget 2000 iterations, tolerance 1e-3 eV/A —
    all from the same regression.
    """
    from atomiverse.minimizer import FIRE

    frame = _dimer_frame(1.5 * _R_STAR)
    opt = _lj_dimer_minimize(
        FIRE(dt0=1.0, dt_max=20.0),
        ForceConverged(ftol=1e-3, rms_ftol=5e-4, max_dtol=0.05, rms_dtol=0.02, etol=1e-6),
    )
    result = opt.run(frame, 2000)

    assert abs(_separation(frame) - _R_STAR) < _R_TOL, (
        f"FIRE stopped at r = {_separation(frame)!r} A, not the analytic minimum r* = {_R_STAR!r} A"
    )
    assert result.converged
    assert "force_converged" in result.stop_reason


# ── variable-cell relaxation ────────────────────────────────
#
# Two Ar atoms 3.0 A apart in a
# 6.0 A cubic cell — compressed well inside the LJ minimum, so the virial
# pressure is positive (compressive) and a P_target = 0 relaxer must
# expand the cell.

_CELL_L0: float = 6.0  # [A] compressed cubic edge
_CELL_DX: float = 3.0  # [A] atom separation
_CELL_ALPHA: float = 0.08  # scale gain (regression value)
_CELL_MAX_SCALE: float = 0.08  # cap on |s-1| per step
_CELL_BULK_MOD: float = 0.5  # [eV/A^3] soft modulus
_CELL_PTOL: float = 5e-4  # [eV/A^3] PressureConverged tolerance

#: Pass gates: L1 > L0 + 0.05 A and |P1| < 5e-2 eV/A^3 — a skeleton
#: expansion test, deliberately NOT an EOS equilibrium.
_CELL_MIN_EXPANSION: float = 0.05  # [A]
_CELL_MAX_ABS_P: float = 5e-2  # [eV/A^3]


def _compressed_cell_frame() -> molpy.Frame:
    """The starting state: 2 Ar atoms in a 6 A cube.

    @return A two-atom molpy.Frame under compressive virial pressure.
    """
    return _dimer_frame(_CELL_DX, box_length=_CELL_L0)


def _pressure(frame: molpy.Frame) -> float:
    """Isotropic virial pressure P = tr(sigma) / (3V) [eV/A^3].

    ``kStress`` is the EXTENSIVE Voigt virial [eV] for every classical
    producer (core/frame_schema.h), which is why this divides by the cell
    volume — the formula
    ``cpu::PressureConverged`` use.

    @param frame: Frame carrying the ``stress`` meta entry and a box.
    @return Pressure [eV/A^3].
    """
    stress = np.asarray(frame.meta["stress"], dtype=np.float64)
    volume = float(frame.box.volume())
    return float((stress[0] + stress[1] + stress[2]) / (3.0 * volume))


def _cell_relax_minimize(optimizer: object, criterion: object) -> Minimize:
    """The cell_lj_pressure driver recipe around *optimizer*.

    @param optimizer: Variable-cell component for ``set_optimizer``.
    @param criterion: Component for ``add_criterion``.
    @return An unbuilt Minimize ready to ``run``.
    """
    opt = Minimize()
    opt.set_optimizer(optimizer)
    opt.add_criterion(criterion)
    opt.set_neighbor(NeighborList(_CUTOFF, _SKIN))
    opt.set_evaluator(LJCut(_EPS, _SIGMA, _CUTOFF))
    return opt


def test_cell_relax_expands_compressed_cell() -> None:
    """IsotropicCellRelax expands the compressed cell and drops |P|.

    Both gates are read off
    the molpy.Frame the Python facade hands back: the relaxed cell is
    written into ``frame.box`` and the virial into ``frame.meta["stress"]``
    by the same ``to_molpy`` boundary MD's NPT cases rely on.

    The 200-iteration budget is the regression's; it deliberately stops on
    the budget rather than on ``PressureConverged`` (measured L1 = 6.3212 A,
    P1 = 1.07e-3 eV/A^3 there), so nothing about convergence is asserted
    here — that is the next case's job.
    """
    from atomiverse.minimizer import IsotropicCellRelax, PressureConverged

    frame = _compressed_cell_frame()
    opt = _cell_relax_minimize(
        IsotropicCellRelax(
            P_target=0.0,
            alpha0=_CELL_ALPHA,
            max_scale=_CELL_MAX_SCALE,
            bulk_mod=_CELL_BULK_MOD,
        ),
        PressureConverged(P_target=0.0, ptol=_CELL_PTOL),
    )
    opt.run(frame, 200)

    length = float(np.asarray(frame.box.lengths, dtype=np.float64)[0])
    assert length > _CELL_L0 + _CELL_MIN_EXPANSION, (
        f"the compressed cell must expand: L1 = {length!r} A is not more "
        f"than L0 + {_CELL_MIN_EXPANSION} = "
        f"{_CELL_L0 + _CELL_MIN_EXPANSION} A"
    )
    assert abs(_pressure(frame)) < _CELL_MAX_ABS_P, (
        f"|P1| = {abs(_pressure(frame))!r} eV/A^3 exceeds the regression's {_CELL_MAX_ABS_P} eV/A^3 gate"
    )


def test_pressure_converged_stops_the_cell_relax() -> None:
    """PressureConverged is effective: it ENDS the loop, early.

    Same recipe and the same 5e-4 eV/A^3 tolerance as the case above; only
    the iteration budget differs. Feasibility is measured, not guessed —
    the C++ recipe reaches |P| < 5e-4 eV/A^3 after 559 iterations (at 200
    it is still 1.07e-3 and stops with an empty ``stop_reason``), so a
    1000-iteration budget must terminate strictly early and name the
    criterion. A criterion that never fires, or one that fires on
    iteration 0 without expanding the cell, fails this.
    """
    from atomiverse.minimizer import IsotropicCellRelax, PressureConverged

    frame = _compressed_cell_frame()
    budget = 1000
    opt = _cell_relax_minimize(
        IsotropicCellRelax(
            P_target=0.0,
            alpha0=_CELL_ALPHA,
            max_scale=_CELL_MAX_SCALE,
            bulk_mod=_CELL_BULK_MOD,
        ),
        PressureConverged(P_target=0.0, ptol=_CELL_PTOL),
    )
    result = opt.run(frame, budget)

    assert result.converged
    assert "pressure_converged" in result.stop_reason
    assert result.iterations < budget, (
        "the loop must stop because the pressure criterion fired, not because the iteration budget ran out"
    )
    # ... and it fired on a RELAXED cell, not on the untouched compressed
    # one. The final residual itself is deliberately not asserted against
    # 5e-4: it is the criterion's own threshold, so re-asserting it here
    # would pin a 0.03% margin (measured 4.998e-4) with no extra meaning.
    length = float(np.asarray(frame.box.lengths, dtype=np.float64)[0])
    assert length > _CELL_L0 + _CELL_MIN_EXPANSION


@pytest.mark.parametrize("check_x", [False, True])
def test_anisotropic_run_masks_compressed_axis(check_x: bool) -> None:
    """Only x bears stress. Holding it fixed leaves a reaction on that axis."""
    from atomiverse.minimizer import AnisotropicCellRelax, StressConverged

    frame = _dimer_frame(_CELL_DX)  # Keep periodic images outside the cutoff.
    opt = _cell_relax_minimize(
        AnisotropicCellRelax(P_target=0, alpha0=_CELL_ALPHA, relax_x=False),
        StressConverged(sigma_target=0, stol=1e-12, check_x=check_x),
    )
    result = opt.run(frame, 1)
    np.testing.assert_array_equal(frame.box.lengths, [_DIMER_BOX] * 3)
    assert frame.meta["stress"][0] > 0
    assert result.iterations == 1
    assert result.converged is (not check_x)
    assert result.stop_reason == ("" if check_x else "stress_converged")


def test_triclinic_cell_relax_shears_cell_in_one_step() -> None:
    """A diagonal dimer drives symmetric xy shear and leaves z unchanged."""
    from atomiverse.minimizer import StressConverged, TriclinicCellRelax

    frame = _dimer_frame(2.0, box_length=24.0)
    frame["atoms"].insert("y", np.array([4.0, 6.0]))
    optimizer = TriclinicCellRelax(alpha0=0.02, max_strain=0.05, bulk_mod=1.0)
    opt = _cell_relax_minimize(optimizer, StressConverged())
    assert opt.run(frame, 1).iterations == 1
    h = np.asarray(frame.box.matrix)
    assert h[0, 1] == h[1, 0] > 0
    np.testing.assert_array_equal(h[2], [0, 0, 24])


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMinimize") else ["cpu"])
@pytest.mark.parametrize("gain,edge", [(0, 16), (384, 17), (1024, 18)])
def test_joint_periodic_pressure_step(device, gain, edge):
    # Wxx = 2. Subtracting the target leaves 1/(3V) before division by B.
    opt = Minimize(device=device, units="lj")
    opt.set_optimizer(
        atv.minimizer.JointIsotropicRelax(
            P_target=1 / 12288,
            alpha0=gain,
            atom_step=0.125,
            bulk_mod=0.5,
            max_scale=0.125,
        )
    )
    opt.set_evaluator(BondHarmonic([2], [2.25]))
    opt.add_criterion(atv.minimizer.PressureConverged(ptol=1e-12))
    frame = _periodic_bond()
    opt.run(frame, 1)
    np.testing.assert_array_equal(frame.box.matrix, edge * np.eye(3))
    np.testing.assert_array_equal(frame["atoms"]["x"], np.array([0.125, 13.875]) * edge / 16)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMinimize") else ["cpu"])
def test_joint_isotropic_relax_scales_the_atomic_step(device) -> None:
    """The affine map acts on both displaced endpoints, reaching exact rest."""
    from atomiverse.minimizer import JointIsotropicRelax

    frame = _dimer_frame(2, 16)
    for axis in "xyz":
        np.asarray(frame["atoms"][axis])[:] += 1
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds

    opt = Minimize(device=device, units="lj")
    opt.set_optimizer(JointIsotropicRelax(atom_step=0.125, alpha0=384, max_scale=0.125))
    opt.set_evaluator(BondHarmonic([2], [2.53125]))
    result = opt.run(frame, 1)
    assert result.iterations == 1 and not result.converged
    np.testing.assert_array_equal(frame.box.matrix, 18 * np.eye(3))
    np.testing.assert_array_equal(frame["atoms"]["x"], [0.984375, 3.515625])
    for axis in "yz":
        np.testing.assert_array_equal(frame["atoms"][axis], [1.125, 1.125])
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [0, 0])
    assert frame.meta["energy"] == 0
    np.testing.assert_array_equal(frame.meta["stress"], np.zeros(6))


# ── ONE evaluator dispatch table ────────────────────────────
#
# Both facades read ONE table (`atomiverse._dispatch`), so every force
# source MD accepts, Minimize accepts. A second copy would be free to
# drift; these cases pin the shared object, not two agreeing dicts.
#
# The assertion compares the attributes of the two public modules, so it does
# not depend on the internal module that holds the table.


@needs("ATV_BUILD_MD")
def test_evaluator_dispatch_is_one_shared_table() -> None:
    """MD and Minimize read the SAME dispatch object, not two copies.

    Identity, not equality: two dicts that happen to agree today drift
    apart at the next binding, and the drift shows up as a force source
    one driver accepts and the other refuses.
    """
    import atomiverse.md as md_facade
    import atomiverse.minimizer as minimizer_facade

    assert md_facade._EVALUATOR_DISPATCH is minimizer_facade._EVALUATOR_DISPATCH


@needs("ATV_BUILD_MD")
def test_minimize_dispatch_covers_every_md_type() -> None:
    """Including capability-gated types.

    ``KSpacePME`` / ``AM1`` / ``PW`` join MD's table only
    on an extension that carries them; asserting key-set equality covers
    them without constructing one.
    """
    import atomiverse.md as md_facade
    import atomiverse.minimizer as minimizer_facade

    assert set(minimizer_facade._EVALUATOR_DISPATCH) == set(md_facade._EVALUATOR_DISPATCH)


def test_set_evaluator_still_rejects_unknown_type() -> None:
    """Generalizing the dispatch must not make it an accept-all."""
    with pytest.raises(TypeError, match="PairLJCut") as exc:
        Minimize().set_evaluator(object())
    assert "PairLJPME" not in str(exc.value)


# ── A chargeless frame under a Coulomb model is refused ─────────────
#
# `cpu::from_molpy` fills an absent `charge` column with zeros, so the molpy
# Frame is the last place where a forgotten column differs from a neutral
# system.


class TestMinimizeFailsLoud:
    """Minimize refuses setups whose silence would look like a result."""

    def test_coulomb_minimize_missing_charge_raises(self, argon_frame: molpy.Frame) -> None:
        """A Coulomb evaluator on a chargeless frame must not optimize.

        Twin of test_md.py::TestCoulombPme::test_coul_cut_missing_charge_raises,
        same fixture and same 3.0 A cutoff: the Ar fixture's cell edge is
        6.8 A, so L/2 = 3.4 A still satisfies the minimum-image convention
        and the missing `charge` column is the only defect in the setup.

        Accept-level on the message: `match="charge"` pins WHAT was wrong,
        not the wording, exactly as the MD twin does.
        """
        assert "charge" not in argon_frame["atoms"], "fixture drift: this case needs a frame WITHOUT a charge column"

        opt = Minimize()
        opt.set_optimizer(LBFGS())
        opt.set_neighbor(NeighborList(3.0, 0.5))
        opt.set_evaluator(CoulCut(3.0))

        with pytest.raises(RuntimeError, match="charge"):
            opt.run(argon_frame, 1)


# ── Late reconfiguration is refused (the MD/MC late-setter contract) ─
#
# Mirror of test_md.py::TestMdLateSetters, which documents the underlying
# defect: `Driver::build()` consumes its pending registrations, so a
# setter called after `run()` cannot reach the compiled plan — it is
# silently dropped, and the NEXT run() dies in a re-build with a
# component-validation error naming the wrong culprit.
#
# bind_mc.cpp's `require_configurable_` is the shipped shape: a
# std::runtime_error naming the refused setter. nanobind maps that to
# RuntimeError, so these cases read the same whether the guard lands in
# the facade or in bind_minimizer.cpp.

#: Contract substring pinned for the implementer, identical to
#: test_md.py's ``_LATE_SETTER_MATCH``. The refusal must contain it and,
#: for the named setters, must also name the setter it refused.
_LATE_SETTER_MATCH: str = r"already run"


class TestMinimizeLateSetters:
    """Reconfiguring a Minimize after its first ``run()`` fails loud.

    Re-running an UNCHANGED configuration stays legal — Minimize is
    re-runnable by contract,
    and chunked optimization is the normal way to interleave analysis.
    """

    #: Two iterations per leg: the minimizer's phase order runs
    #: `search_direction` BEFORE `force`, so iteration 0 has no forces yet
    #: and moves nothing (measured on the C++ driver). One iteration would
    #: therefore be a no-op leg and could not show that leg two advances.
    _ITERS: int = 2

    @staticmethod
    def _stretched_dimer_minimize() -> Minimize:
        """LBFGS on a dimer far from r*, so every leg has work left."""
        return _lj_dimer_minimize(
            LBFGS(memory=5, alpha0=0.01, max_ls=10),
            ForceConverged(ftol=0.01, rms_ftol=0.005, max_dtol=0.05, rms_dtol=0.02, etol=1e-6),
        )

    def test_late_set_evaluator_raises(self) -> None:
        """A force term added after the run cannot reach the plan."""
        opt = self._stretched_dimer_minimize()
        opt.run(_dimer_frame(1.2 * _R_STAR), self._ITERS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            opt.set_evaluator(LJCut(_EPS, _SIGMA, _CUTOFF))
        assert "set_evaluator" in str(excinfo.value), (
            "the refusal must name the setter it refused, like bind_mc.cpp's require_configurable_"
        )

    def test_late_set_optimizer_raises(self) -> None:
        """Swapping the optimizer mid-chain is a new configuration.

        The minimizer's own version of test_md.py's integrator case: a
        re-build that happened to satisfy its component checks would
        optimize *something*, just not with the algorithm the caller
        configured.
        """
        opt = self._stretched_dimer_minimize()
        opt.run(_dimer_frame(1.2 * _R_STAR), self._ITERS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            opt.set_optimizer(LBFGS(memory=5, alpha0=0.01, max_ls=10))
        assert "set_optimizer" in str(excinfo.value)

    def test_late_set_neighbor_raises(self) -> None:
        """The neighbor list is part of the compiled plan too."""
        opt = self._stretched_dimer_minimize()
        opt.run(_dimer_frame(1.2 * _R_STAR), self._ITERS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            opt.set_neighbor(NeighborList(_CUTOFF, _SKIN))
        assert "set_neighbor" in str(excinfo.value)

    def test_late_add_criterion_raises(self) -> None:
        """Changing the stop policy after the fact is a reconfiguration.

        Loosening a tolerance changes no physics, which is exactly why it
        must refuse: it is the cheapest way to make the next ``run()``
        report a convergence that the compiled plan never judged.
        """
        opt = self._stretched_dimer_minimize()
        opt.run(_dimer_frame(1.2 * _R_STAR), self._ITERS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            opt.add_criterion(ForceConverged(ftol=0.5, rms_ftol=0.3, max_dtol=0.5, rms_dtol=0.3, etol=1e-3))
        assert "add_criterion" in str(excinfo.value)

    def test_late_on_phase_raises(self) -> None:
        """The escape hatch refuses at ``on()``, not at ``add()``.

        Same ruling as MD (test_md.py::TestMdLateSetters): ``on(phase)`` is
        the registration entry point and the earliest clean observable, so
        ``PhaseBuilder`` needs no guard of its own.
        """
        opt = self._stretched_dimer_minimize()
        opt.run(_dimer_frame(1.2 * _R_STAR), self._ITERS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH):
            opt.on("force")

    def test_two_runs_same_config_still_advance(self) -> None:
        """Chunked minimization stays legal and keeps making progress.

        The refusal above is about *changing* the configuration, never
        about running again. A guard that turned ``run()`` itself into a
        one-shot would pass every case above and break this one.
        """
        frame = _dimer_frame(1.2 * _R_STAR)
        opt = self._stretched_dimer_minimize()

        opt.run(frame, self._ITERS)
        r_mid = _separation(frame)

        result = opt.run(frame, self._ITERS)
        r_after = _separation(frame)

        assert result.iterations == self._ITERS
        assert r_after != r_mid, (
            "the second run() of an unchanged configuration must keep optimizing the same compiled plan"
        )
        assert abs(r_after - _R_STAR) < abs(r_mid - _R_STAR), "the second leg must move the dimer TOWARD the minimum"


# ── reproducibility: identical input → identical minimization ────────

_REPRO_SCRIPT = r"""
import numpy as np, molpy
from atomiverse.longrange import CoulLong, KSpacePPPM
from atomiverse.minimizer import LBFGS, ForceConverged, Minimize
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut
rng = np.random.default_rng(3)
side, a = 4, 2.9
g = np.arange(side) * a
xyz = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T + rng.normal(0, 0.15, (side**3, 3))
q = np.array([1.0 if (i + j + k) % 2 == 0 else -1.0 for i in range(side) for j in range(side) for k in range(side)])
frame = molpy.Frame(); frame.meta["units_style"] = "lj"; atoms = molpy.Block()
for axis, col in zip("xyz", xyz.T): atoms.insert(axis, col.copy())
atoms.insert("mass", np.full(len(q), 30.0)); atoms.insert("charge", q)
atoms.insert("atomic_number", np.full(len(q), 11, dtype=np.uint32))
frame["atoms"] = atoms; frame.box = molpy.Box.cube(side * a)
opt = Minimize()
opt.add_criterion(ForceConverged(ftol=0.05, rms_ftol=0.03, max_dtol=0.0, rms_dtol=0.0, etol=0.0))
opt.set_optimizer(LBFGS(memory=5, alpha0=0.01, max_ls=10))
opt.set_neighbor(NeighborList(5.5, 0.5))
opt.set_evaluator(LJCut(0.01, 2.6, 5.5))
opt.set_evaluator(CoulLong(0.6, 5.5))
opt.set_evaluator(KSpacePPPM(0.6, grid_spacing=0.6, order=5))
r = opt.run(frame, 300)
print(r.iterations, r.stop_reason, repr(float(frame.meta["energy"])))
"""


@needs("ATV_BUILD_KSPACE")
def test_pppm_minimization_reproduces_across_processes() -> None:
    """A timed FFTW plan could differ between processes and change the path;
    two fresh interpreters at the same thread count must agree bit for bit."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, OMP_NUM_THREADS="2")
    runs = [
        subprocess.run([sys.executable, "-c", _REPRO_SCRIPT], env=env, check=True, capture_output=True, text=True)
        .stdout.strip()
        .splitlines()[-1]
        for _ in range(2)
    ]
    assert runs[0] == runs[1], runs


def _spring_frame(h, xyz, bonds):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.asarray(h).tolist()))
    atoms = molpy.Block()
    for key, column in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    block = molpy.Block()
    for key, column in zip(("atomi", "atomj", "type_id"), np.asarray(bonds).T, strict=True):
        block.insert(key, column.astype(np.uint32))
    frame["bonds"] = block
    return frame


def _check_spring_state(frame, h, xyz, energy, forces, virial, errors, target):
    # Relative tolerance at every nonzero reference, absolute only at zero.
    def check(actual, expected):
        ref = np.asarray(expected)
        diff = np.abs(np.asarray(actual) - ref)
        assert np.all(diff <= np.where(ref == 0, 1e-12, 1e-8 * np.abs(ref))), (actual, expected)

    atoms = frame["atoms"]
    check(frame.box.matrix, h)
    check(np.column_stack([atoms[k] for k in "xyz"]), xyz)
    check(frame.meta["energy"], energy)
    check(np.column_stack([atoms["f" + k] for k in "xyz"]), forces)
    check(frame.meta["stress"], virial)
    measured = np.array(frame.meta["stress"]) / abs(np.linalg.det(frame.box.matrix))
    check(measured - np.array([t or 0 for t in target]), errors)


# Closed form evaluated with Decimal (55 digits). The +x image gives d=(2,-3,6),
# K=3.5 and r0=8, so F_j=d at step zero. For step one use d'=A d,
# F_j=7(8-|d'|)d'/|d'| and W=d' outer F_j. In units of 1/640 the
# strain entries are (3,11,20,-1,2,-4) before applying the selection.
@pytest.mark.parametrize(
    "kind,h,xyz,energy,force,virial,errors",
    [
        (
            "full",
            [[16.075, 1.978125, 1.075], [-0.025, 20.340625, 2.9], [0.05, -0.11875, 24.734375]],
            [[15.06875, 9.10625, 4.115625], [1.0265625, 6.0390625, 10.278125]],
            2.069113872257935,
            [1.5130313491544976, -2.3015288547092627, 4.6239912715128995],
            [
                3.0757090394531272,
                7.116758755421298,
                28.72654577427389,
                -4.678576624963673,
                9.399707256622316,
                -14.298248009881295,
            ],
            [
                0.00024981418606343745,
                0.0011397354050396253,
                0.0028982974153705797,
                -0.00005723320462685834,
                0.00011972421505628537,
                -0.00046455198944124167,
            ],
        ),
        (
            "masked",
            [[16.075, 2.009375, 1.0796875], [0, 20, 2.85], [0.05, -0.11875, 24.734375]],
            [[15.0828125, 8.975, 4.115625], [1.0359375, 5.9375, 10.278125]],
            2.2032811033765936,
            [1.56301892207076, -2.340915858632941, 4.787799101813052],
            [
                3.16999775132476,
                7.110531920597558,
                29.744201920013587,
                -4.747669975789933,
                9.710255053364596,
                -14.542939771757146,
            ],
            [
                0.0002681953253941503,
                0.0008936479312897807,
                0.0030871940673839935,
                -0.0005966846784023329,
                0.00017871310767884557,
                -0.0005256657277819792,
            ],
        ),
        (
            "ortho",
            [[16.075, 0, 0], [0, 20.34375, 0], [0, 0, 24.75]],
            [[15.0703125, 9.1546875, 4.125], [1.0046875, 6.103125, 10.3125]],
            2.320600046316265,
            [1.593874066386458, -2.4205568053287343, 4.908041448592825],
            [
                3.2026907021452886,
                7.386480376260965,
                30.368506463168107,
                -4.863806330707425,
                9.862095785766208,
                -14.977195232971543,
            ],
            [
                0.00026548415316270737,
                0.0011730164330378374,
                0.0031009877832995393,
                -0.0006009233484656045,
                0.001218462089054682,
                -0.0018504327060060606,
            ],
        ),
    ],
)
@pytest.mark.parametrize("steps", [0, 1])
def test_cell_target_periodic_image(kind, h, xyz, energy, force, virial, errors, steps):
    ortho = kind == "ortho"
    start = np.diag([16, 20, 24]) if ortho else [[16, 2, 1], [0, 20, 3], [0, 0, 24]]
    coords = [[15, 9, 4], [1, 6, 10]]
    frame = _spring_frame(start, coords, [(0, 1, 0)])
    target = [t / 7680 for t in (1, -2, 5, -4, 8, -10)]
    if kind == "masked":
        target[1] = target[3] = None
    if ortho:
        target[3:] = [None] * 3
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    opt.add_criterion(atv.minimizer.StressConverged(stol=1e-12))
    if ortho:
        cell = atv.minimizer.AnisotropicCellRelax(target=target[:3], alpha0=12, max_scale=1 / 32, bulk_mod=1)
    else:
        cell = atv.minimizer.TriclinicCellRelax(target=target, alpha0=12, max_strain=1 / 32, bulk_mod=1)
    opt.set_optimizer(cell)
    opt.set_evaluator(atv.potentials.bond.Harmonic([3.5], [8]))
    result = opt.run(frame, steps)
    assert (result.iterations, result.converged, result.stop_reason) == (steps, False, "")
    if not steps:
        h, xyz, energy, force, virial = start, coords, 3.5, [2, -3, 6], [4, 9, 36, -6, 12, -18]
        errors = np.array(virial) / 7680 - np.array([t or 0 for t in target])
    _check_spring_state(frame, h, xyz, energy, [-np.array(force), force], virial, errors, target)


@pytest.mark.parametrize("s", [-0.25, 0.25])
@pytest.mark.parametrize("steps", [0, 1])
def test_triclinic_shear_vetoes_diagonal_convergence(s, steps):
    # Two orthogonal springs d=(1,+/-1,0), K=2 and r0=sqrt(2)(1+/-s).
    # After symmetric shear g, E=8(s-g)^2 and Wxy=8(s-g).
    xyz = np.array([[3, 3, 3], [4, 4, 3], [9, 9, 9], [10, 8, 9]])
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    opt.set_optimizer(atv.minimizer.TriclinicCellRelax(alpha0=512, bulk_mod=1, max_strain=0.25))
    opt.add_criterion(atv.minimizer.StressConverged(stol=1 / 8192))
    opt.set_evaluator(atv.potentials.bond.Harmonic([2, 2], [np.sqrt(2) * (1 + s), np.sqrt(2) * (1 - s)]))
    g = steps * s / 2
    a = np.array([[1, g, 0], [g, 1, 0], [0, 0, 1]])
    w = 8 * (s - g)
    forces = (w / 2) * np.array([[-1, -1, 0], [1, 1, 0], [1, -1, 0], [-1, 1, 0]])
    virial = np.array([g * w, g * w, 0, w, 0, 0])
    errors = virial / (4096 * (1 - g * g))
    assert max(abs(errors[:3])) < 1 / 8192 < abs(errors[3])
    for _ in range(2):
        frame = _spring_frame(16 * np.eye(3), xyz, [(0, 1, 0), (2, 3, 1)])
        result = opt.run(frame, steps)
        assert (result.iterations, result.converged, result.stop_reason) == (steps, False, "")
        _check_spring_state(frame, 16 * a, xyz @ a, 8 * (s - g) ** 2, forces, virial, errors, [0] * 6)


@pytest.mark.parametrize("ortho", [True, False])
@pytest.mark.parametrize("target", [(None, 0, None), (2 / 4096, None, None)])
def test_cell_automatic_convergence_at_selected_target(ortho, target):
    # Initial Wxx=2. Either a large reaction or an exactly attained pressure.
    cell = (
        atv.minimizer.AnisotropicCellRelax(target=target)
        if ortho
        else atv.minimizer.TriclinicCellRelax(target=target + (None,) * 3)
    )
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    opt.set_optimizer(cell)
    opt.set_evaluator(BondHarmonic([2], [2.25]))
    frame = _periodic_bond()
    r = opt.run(frame, 3)
    assert (r.iterations, r.converged, r.stop_reason) == (1, True, "stress_converged")
    np.testing.assert_array_equal(frame.box.matrix, 16 * np.eye(3))
    np.testing.assert_array_equal(frame.meta["stress"], [2, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("component", [True, False])
def test_cell_replacement_recomputes_default_after_build(component):
    # The x spring has |F| = 4/32 > ftol but Wxx/V = 0.25/4096 < stol.
    # A stress test accepts it, while the default force test must continue.
    scalar = atv.minimizer.AnisotropicCellRelax(P_target=0)
    selected = atv.minimizer.AnisotropicCellRelax(target=(None, 0, None))
    first, last = (scalar, selected) if component else (selected, scalar)
    for replace in (False, True):
        opt = Minimize(device="cpu", units="lj")
        opt.set_evaluator(BondHarmonic([2], [2.03125]))
        if replace:
            opt.set_optimizer(first)
            opt.build()
        opt.set_optimizer(last)
        opt.build()
        result = opt.run(_periodic_bond(), 1)
        assert result.converged == component
        assert result.stop_reason == ("stress_converged" if component else "")


@pytest.mark.parametrize("criterion_first", [True, False])
@pytest.mark.parametrize("criterion", [{"sigma_target": 0}, {"target": (0, 0, 0, 0, 0, 1)}, {"check_x": True}])
def test_cell_rejects_conflicting_objective(criterion_first, criterion):
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    check = atv.minimizer.StressConverged(**criterion)
    if criterion_first:
        opt.add_criterion(check)
    opt.set_optimizer(atv.minimizer.TriclinicCellRelax())
    if not criterion_first:
        opt.add_criterion(check)
    opt.set_evaluator(BondHarmonic([2], [2.25]))
    with pytest.raises(ValueError, match="conflicts"):
        opt.run(_periodic_bond(), 1)


def test_cell_rejects_malformed_or_ambiguous_targets():
    tri = atv.minimizer.TriclinicCellRelax
    ortho = atv.minimizer.AnisotropicCellRelax
    stress = atv.minimizer.StressConverged
    for cls, n in [(tri, 6), (ortho, 3), (stress, 6)]:
        with pytest.raises(TypeError):
            cls(target=(1,) * (n + 1))
        for bad in [None, np.inf, np.nan]:
            opt = atv.minimizer.Minimize(device="cpu", units="lj")
            register = opt.add_criterion if cls is stress else opt.set_optimizer
            with pytest.raises(ValueError, match="Stress target"):
                register(cls(target=(bad,) * n))
    with pytest.raises(TypeError):
        ortho(target=(0,) * 6)
    with pytest.raises(TypeError):
        ortho(P_target=0, target=(0,) * 3)
    with pytest.raises(TypeError):
        stress(target=(0,) * 6, check_y=False)
    with pytest.raises(ValueError, match="max_strain"):
        atv.minimizer.Minimize(device="cpu").set_optimizer(tri(max_strain=np.inf))


def test_triclinic_adds_stress_alongside_force_policy():
    # The loose force policy alone would pass. A tiny strain cannot
    # resolve the initial pressure 2/4096 in one step.
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    opt.add_criterion(ForceConverged(2, 2, 1, 1, 1e31))
    opt.set_optimizer(atv.minimizer.TriclinicCellRelax(alpha0=1e-5))
    opt.set_evaluator(BondHarmonic([2], [2.25]))
    assert not opt.run(_periodic_bond(), 1).converged


def test_triclinic_first_converged_geometry_satisfies_six_spring_law():
    # At d*, each force is -0.08 d* so the tensor below is attainable.
    # Check the instantaneous force law without fixing the final rotation.
    d = np.array([[2, 0, 0], [0, 3, 0], [0, 0, 4], [1, 2, 0], [2, 0, -3], [0, 3, 1]], dtype=float)
    rest = 0.96 * np.linalg.norm(d, axis=1)
    voigt = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
    target = (-0.08 * (d.T @ d) / 4096)[voigt]
    perturb = np.array([[1.01, 0.003, -0.004], [0.003, 0.992, 0.002], [-0.004, 0.002, 1.006]])
    start = (np.vstack((np.zeros(3), d)) + 6) @ perturb.T
    stol = 1e-10

    def run(budget):
        frame = _spring_frame(16 * perturb, start, [(0, i + 1, i) for i in range(6)])
        opt = atv.minimizer.Minimize(device="cpu", units="lj")
        opt.set_optimizer(atv.minimizer.TriclinicCellRelax(target=target.tolist(), alpha0=64, bulk_mod=1))
        opt.add_criterion(atv.minimizer.StressConverged(target=target.tolist(), stol=stol))
        opt.set_evaluator(BondHarmonic([1] * 6, rest.tolist()))
        result = opt.run(frame, budget)
        h = np.asarray(frame.box.matrix)
        xyz = (np.vstack((np.zeros(3), d)) + 6) @ h.T / 16
        # Evaluate the spring law at the reported sites. The separate
        # affine coordinate check below also catches fractional drift.
        actual = np.column_stack([frame["atoms"][k] for k in "xyz"])
        vectors = actual[1:] - actual[0]
        lengths = np.linalg.norm(vectors, axis=1)
        dr = lengths - rest
        forces = -2 * (dr / lengths)[:, None] * vectors
        w = (vectors.T @ forces)[voigt]
        volume = abs(np.linalg.det(h))
        # A rounded bond length changes the last bits of its force, which
        # subtraction of the nearly attained target amplifies. Check the
        # six signed errors by virtual work using the published site forces.
        # Independently check every force and W against Hooke's law above.
        site_forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])[1:]
        errors = (vectors.T @ site_forces)[voigt] / volume - target
        _check_spring_state(frame, h, xyz, dr @ dr, np.vstack((-forces.sum(axis=0), forces)), w, errors, target)
        peak = max(abs(w / volume - target))
        assert max(abs(errors)) == pytest.approx(peak, rel=1e-8, abs=0)
        return result, peak

    result, peak = run(5000)
    assert result.converged and result.stop_reason == "stress_converged" and peak < stol
    earlier, peak = run(result.iterations - 1)
    assert earlier.iterations == result.iterations - 1 and peak >= stol
    assert not earlier.converged and earlier.stop_reason == ""
