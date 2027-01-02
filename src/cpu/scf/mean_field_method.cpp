/// @file src/cpu/scf/mean_field_method.cpp
/// @brief `MeanFieldMethod<D>`: lifecycle, entry points and the SCF loop, a
///        Driver<scf::Phase> over the stages of `scf/stages/`. Settings, integrals,
///        guess, results and dynamics are in the mean_field_*.cpp files; the
///        per-method constructor defaults and resolve_occupation are in
///        rhf.cpp, uhf.cpp, rks.cpp, uks.cpp and the like.

#include "atomiverse/cpu/scf/methods.h"
#include "mean_field_vv10.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <omp.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/observe/mulliken.h"
#include "atomiverse/cpu/scf/dftd4.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/mean_field_energy.h"
#include "atomiverse/cpu/scf/internal/pcm.h"
#include "atomiverse/cpu/scf/internal/scf_moments.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/stages/rohf_occupation_stage.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf
{

namespace
{

/// @brief Refuse a standalone (non-nested) entry under Car-Parrinello.
///
/// `calc_energy` / `calc_forces` evaluate ONE geometry, and CP is the dynamics of the
/// electrons ALONG a nuclear trajectory — there is no trajectory here to
/// follow, so the request is meaningless rather than merely unsupported.
/// Hence `std::logic_error`, matching the GPW twin's entry-point convention.
/// @param cpmd  The method's `cpmd` flag.
/// @param entry Fully-qualified entry name, interpolated into the message.
/// @throws std::logic_error when `cpmd` is true.
void refuse_standalone_cpmd(bool cpmd, const char* entry)
{
    if (!cpmd)
        return;
    throw std::logic_error(std::string(entry) + ": cpmd = true is a nested-MD-force-slot method — the electrons "
                                                "follow the nuclei, and a standalone single point has no nuclear "
                                                "trajectory. Bind this method at md::Phase::force in a cpu::md::MD "
                                                "loop, or clear cpmd.");
}

} // namespace

// ── Lifecycle ────────────────────────────────────────────────────────────────

template <typename D>
xc::XCType MeanFieldMethod<D>::select_functional_(std::shared_ptr<const ATV::electronic::XcFunctional> functional,
                                                  ATV::electronic::XcSpin spin)
{
    using namespace ATV::electronic;
    if (!functional)
        throw std::invalid_argument("KS: XC provider must not be null");
    const auto mask = static_cast<unsigned>(functional->ingredients());
    if ((mask & 1u) == 0 || (mask & ~7u) != 0)
    {
        throw std::invalid_argument("KS: molecular grids implement rho/sigma/tau "
                                    "only; Laplacian unavailable");
    }
    if (!functional->supports(spin, XcOrder::Energy) || !functional->supports(spin, XcOrder::First))
    {
        throw std::invalid_argument("KS: XC provider requires energy and first "
                                    "derivatives for this spin");
    }
    const auto* builtin = dynamic_cast<const xc::BuiltinXc*>(functional.get());
    xc_type_ = builtin ? builtin->type() : xc::XCType::Custom;
    xc_functional_ = std::move(functional);
    return xc_type_;
}

template <typename D>
MeanFieldMethod<D>::MeanFieldMethod(BasisSet basis_in, int charge_in) : basis_(basis_in), charge_(charge_in)
{
}

template <typename D>
MeanFieldMethod<D>::~MeanFieldMethod() = default;

template <typename D>
// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime has to end the program
MeanFieldMethod<D>::MeanFieldMethod(MeanFieldMethod&&) noexcept = default;

template <typename D>
double MeanFieldMethod<D>::residual_tol_(double tol) const
{
    return residual_.value_or(std::sqrt(tol));
}

// ── Stage wiring + Plan compile (lazy, once) ─────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::release_host_plan_()
{
    if (host_registered_ && host_runtime_)
        host_runtime_->destroy_plan(this->plan());
    host_registered_ = false;
}

template <typename D>
void MeanFieldMethod<D>::reset_built_driver_()
{
    // Drop the wired stages and every trace of their Plan / criterion
    // registration, so ensure_driver_built_ can rebind cleanly against the
    // current object. Reaches the loop-node internals directly (they are
    // protected precisely so a subclass can drive its own loop). A parent
    // Runtime that holds the old stages releases them first.
    release_host_plan_();
    fock_stage_ = nullptr;
    rohf_couple_stage_ = nullptr;
    mix_stage_ = nullptr;
    diag_stage_ = nullptr;
    density_stage_ = nullptr;
    converged_stage_ = nullptr;
    soscf_stepper_ = nullptr;
    this->pending_.clear();
    this->owned_components_.clear();
    this->plan_ = {};
    this->criteria_.clear();
    this->criteria_owned_.clear();
    this->backend_.reset();
    driver_built_ = false;
}

template <typename D>
void MeanFieldMethod<D>::ensure_driver_built_()
{
    if (driver_built_)
    {
        if (wired_self_ == this && !stages_stale_)
            return;
        // A move invalidates the references of the stages, a setter the values
        // that they copied.
        reset_built_driver_();
    }

    // Each stage holds references to members of this method; the settings are captured by value.
    // The caller (drive_scf_) sets restricted_ and is_hf_ before.
    //
    // ROHF (RestrictedOpen) is the same stage sequence with a hybrid wiring:
    // unrestricted Fock build → RohfCoupleStage (F_α/F_β → Roothaan F_eff in
    // the α channel; mix @ order −1) → single-channel DIIS on F_eff with the
    // P_tot commutator → restricted diagonalization (one MO set, C_β = C_α) →
    // unrestricted split-occupation density whose energy reads the preserved
    // TRUE spin Focks (never F_eff).
    // Generalized (GHF) is a single-channel loop at spinor dimension 2n:
    // FockStage/DensityStage take the explicit spinor branch, while the
    // mix / diagonalize / converged stages run their restricted
    // (single-channel) path unchanged — on the 2n-dimensional members with
    // the spinor metric S⊗1₂ (the DIIS error FPS − SPF is then exactly the
    // spinor commutator).
    const bool rohf = (spin_ == SpinType::RestrictedOpen);
    const bool generalized = (spin_ == SpinType::Generalized);
    // RI (density fitting) covers the RHF/UHF and RKS/UKS Fock builds only. ROHF with RI is not
    // validated, GHF uses the exact spin-block J/K engine, and the SOSCF stepper builds an exact Fock
    // matrix that would not match a fitted loop.
    if (ri_ != RI::None || coulomb_ == Coulomb::RI)
    {
        if (rohf)
        {
            throw std::runtime_error("MeanFieldMethod: RI (density fitting) is not wired for "
                                     "ROHF in this link — use set_density_fitting(RI::None).");
        }
        if (generalized)
        {
            throw std::runtime_error("MeanFieldMethod: RI (density fitting) is not wired for "
                                     "GHF — use direct or CFMM J with "
                                     "set_density_fitting(RI::None).");
        }
        if (soscf_)
        {
            throw std::runtime_error("MeanFieldMethod: RI (density fitting) cannot be combined "
                                     "with soscf — the CIAH stepper builds exact-ERI Fock "
                                     "matrices internally and would be inconsistent with the "
                                     "fitted SCF loop.");
        }
    }
    if (coulomb_ == Coulomb::CFMM && ri_ != RI::None)
    {
        throw std::runtime_error("MeanFieldMethod: Coulomb::CFMM is mutually exclusive with "
                                 "RI::J/JK — pick one J route (CFMM multipole or density fitting).");
    }
    fock_stage_ = std::make_unique<FockStage>(
        restricted_, is_hf_, xc_type_, grid_level_, n_radial_, n_angular_, exact_exchange_.value_or(-1.0),
        /*fixed_grid=*/nullptr, integral_view_(), P_alpha_, P_beta_, F_alpha_, F_beta_, J_, e_xc_grid_,
        e_exact_exchange_, int_n_alpha_, int_n_beta_, ri_, aux_basis_, generalized, pcm_.get(), e_solvent_,
        e_pcm_fock_half_, coulomb_, cfmm_order_, cfmm_threshold_, xc_functional_.get(), max_memory_mb_, mpi_);
    if (rohf)
    {
        rohf_couple_stage_ = std::make_unique<RohfCoupleStage>(S_, P_alpha_, P_beta_, F_alpha_, F_beta_,
                                                               F_alpha_uncoupled_, F_beta_uncoupled_, P_total_);
    }
    if (soscf_)
    {
        soscf_stepper_ = std::make_unique<internal::SOSCFStepper>(
            restricted_, integral_view_(), n_alpha_, n_beta_, Hcore_, v_nuc_, F_alpha_, F_beta_, P_alpha_, P_beta_,
            C_alpha_, C_beta_, eig_alpha_, eig_beta_, soscf_max_micro_, soscf_trust_);
    }
    mix_stage_ = std::make_unique<MixStage>(restricted_ || rohf || generalized, diis_history_ > 0, diis_start_,
                                            std::max(diis_history_, 1), level_shift_, mixer_, mixer_switch_tol_, soscf_,
                                            soscf_start_, S_, X_, rohf ? P_total_ : P_alpha_, P_beta_, iter_, e_total_,
                                            F_alpha_, F_beta_, err_alpha_, err_beta_, soscf_active_);
    internal::RhfSymmetry* symmetry = nullptr;
    if constexpr (std::is_same_v<D, RHF>)
        symmetry = static_cast<D*>(this)->symmetry_.get();
    diag_stage_ = std::make_unique<DiagonalizeStage>(restricted_ || rohf || generalized, F_alpha_, F_beta_, S_, X_,
                                                     n_dropped_, C_alpha_, C_beta_, eig_alpha_, eig_beta_,
                                                     soscf_stepper_.get(), soscf_active_, symmetry);
    density_stage_ = std::make_unique<DensityStage>(
        restricted_, is_hf_, damping_, C_alpha_, C_beta_,
        rohf ? F_alpha_uncoupled_ : (is_hf_ ? fock_stage_->physical_alpha_ : F_alpha_),
        rohf ? F_beta_uncoupled_ : (is_hf_ ? fock_stage_->physical_beta_ : F_beta_), Hcore_, J_, n_alpha_, n_beta_,
        n_basis_, diis_active_, e_xc_grid_, e_exact_exchange_, v_nuc_, P_alpha_, P_beta_, e_total_, e_one_, e_coulomb_,
        generalized, e_solvent_, e_pcm_fock_half_, S_, mom_, mom_ref_C_alpha_, mom_ref_C_beta_);
    converged_stage_ = std::make_unique<ScfConverged>(tol_, residual_tol(), restricted_ || rohf || generalized,
                                                      e_total_, err_alpha_, err_beta_);

    this->on(ATV::scf::Phase::fock).add_ref(*fock_stage_);
    if (rohf)
    {
        this->on(ATV::scf::Phase::mix)
            .add_ref(*rohf_couple_stage_,
                     /*order=*/-1);
    }
    this->on(ATV::scf::Phase::mix).add_ref(*mix_stage_);
    this->on(ATV::scf::Phase::diagonalize).add_ref(*diag_stage_);
    if (rohf && is_hf_)
    {
        this->on(ATV::scf::Phase::diagonalize)
            .add(RohfOccupationStage(n_basis_, n_alpha_, n_beta_, F_alpha_uncoupled_, C_alpha_, C_beta_, eig_alpha_,
                                     eig_beta_),
                 +1);
    }
    this->on(ATV::scf::Phase::density).add_ref(*density_stage_);
    this->add_criterion_ref(*converged_stage_);

    // Whole-molecule serial evaluator — no spatial decomposition.
    this->set_serial_on_replica();
    this->build(); // Driver::build — compile the Plan (un-hidden via using).
    driver_built_ = true;
    stages_stale_ = false;
    wired_self_ = this;
}

template <typename D>
void MeanFieldMethod<D>::check_drive_options_(const DriveOpts& opts) const
{
    if (frozen_polarization_ && opts.forces)
        throw std::invalid_argument("Nonequilibrium C-PCM is energy only, forces are unavailable");
    if constexpr (std::is_same_v<D, RHF>)
    {
        if (frozen_polarization_ && static_cast<const D*>(this)->periodic())
            throw std::invalid_argument("Nonequilibrium C-PCM requires molecular RHF");
    }
    if (!vv10_)
        return;
    if (opts.forces)
        refuse_with_vv10("analytic forces");
    if (opts.nested)
        refuse_with_vv10("a parent loop");
    if (solvent_eps_ > 0)
        refuse_with_vv10("a continuum solvent");
    if (dispersion_)
        refuse_with_vv10("the D4 correction, which would count the dispersion twice");
    if (exact_exchange_)
        refuse_with_vv10("set_exact_exchange");
    if (soscf_)
        refuse_with_vv10("set_soscf");
    if (mom_ != MomStyle::Off)
        refuse_with_vv10("a MOM reference");
}

// ── THE funnel ───────────────────────────────────────────────────────────────

template <typename D>
void MeanFieldMethod<D>::drive_scf_(Frame& frame, const SCFInitialGuess* guess, const DriveOpts& opts)
{
    // A failed/retried solve must not expose an accepted result.
    *has_result_sp_ = false;
    e_nlc_ = 0;
    check_drive_options_(opts);
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (opts.nested && host_runtime_)
                binding.emplace(*host_runtime_, native);
            drive_scf_(native, guess, opts);
        });
        return;
    }
    if (xc_type_ == xc::XCType::Custom && exact_exchange_.value_or(0.0) > 0)
        throw std::invalid_argument("Custom XC: exact-exchange overrides are unsupported");
    match_history_(frame);
    SCFInitialGuess density_guess;
    bool predicted = false;
    const SCFInitialGuess* effective_guess = resolve_guess_(guess, opts, density_guess, predicted);

    if (opts.apply_aspc && use_predictor_ && predicted)
    {
        // ASPC corrector: short SCF at loosened tol; fall back to full solve.
        DriveOpts copts = opts;
        copts.max_iter = corrector_steps_;
        copts.tol_override = corrector_tol_;
        copts.apply_aspc = false;
        // A missed corrector that will be solved again writes nothing: only
        // the full solve below contributes to the driver-owned accumulators.
        // Without the fallback the fixed corrector steps are the result.
        copts.unconverged = fallback_full_scf_ ? Unconverged::retry : Unconverged::accept;
        drive_scf_core_(frame, effective_guess, copts);
        if (!this->converged() && fallback_full_scf_)
        {
            DriveOpts full = opts;
            full.apply_aspc = false;
            drive_scf_core_(frame, effective_guess, full);
        }
    }
    else
    {
        DriveOpts core = opts;
        core.apply_aspc = false;
        drive_scf_core_(frame, effective_guess, core);
    }

    // Converged densities live on the plainly-named members; the restricted
    // alpha member carries the factor-2 total density (old result convention).
    const RealMatrix& P_alpha = P_alpha_;
    const RealMatrix& P_beta = restricted_ ? P_alpha_ : P_beta_;

    // XL-BOMD: exactly one auxiliary propagation per converged nested run —
    // the recursion is integrating the nuclear trajectory, so a standalone
    // single point (no nuclear step) must not enter it, and an unconverged
    // step has no density worth propagating (its residual would leak into
    // every later guess). Both cases match the GPW evaluator's treatment.
    if (opts.apply_aspc && opts.nested && xl_alpha_)
    {
        if (this->converged())
        {
            xl_alpha_->advance(P_alpha);
            if (xl_beta_)
                xl_beta_->advance(P_beta);
            ++xl_advances_;
        }
        else
        {
            xl_alpha_->reset();
            if (xl_beta_)
                xl_beta_->reset();
        }
    }

    if (opts.apply_aspc && this->converged() && use_predictor_ && aspc_alpha_ && aspc_beta_)
    {
        if (predicted)
        {
            xt::xtensor<double, 2> Pa_corr;
            xt::xtensor<double, 2> Pb_corr;
            aspc_alpha_->correct(P_alpha, density_guess.P_alpha, Pa_corr);
            aspc_beta_->correct(P_beta, density_guess.P_beta, Pb_corr);
            aspc_alpha_->record(Pa_corr);
            aspc_beta_->record(Pb_corr);
        }
        else
        {
            aspc_alpha_->record(P_alpha);
            aspc_beta_->record(P_beta);
        }
    }
    if (opts.warm_start && this->converged())
    {
        has_last_density_ = true;
        last_P_alpha_ = P_alpha;
        last_P_beta_ = P_beta;
    }
    // One publication after the FINAL attempt and every requested epilogue.
    // Read method-owned effective nuclei and the accepted loop density, also
    // used by the force projector. Never run an SCF or rebuild a determinant.
    if (this->converged())
    {
        if constexpr (std::is_same_v<D, RKS> || std::is_same_v<D, UKS>)
        {
            if (opts.write_energy || opts.forces)
            {
                const RealMatrix total = restricted_ ? P_alpha_ : RealMatrix(P_alpha_ + P_beta_);
                internal::ScfMoments{ints_atoms_, *ints_shells_sp_, total, *ints_c2s_sp_}.publish(frame);
            }
        }
        *has_result_sp_ = true;
    }
}

template <typename D>
int MeanFieldMethod<D>::run_loop_(Frame& frame, cpu::Runtime* host, int budget)
{
    const auto saved_window = frame.resolution_window();
    // Nested: the stage plan runs on the parent Runtime (an electronic,
    // non-physical plan borrows its services without touching geometry).
    // Standalone: this method is the root loop and owns its backend.
    cpu::Context* host_ctx = nullptr;
    LoopServices parent_loop{};
    if (host)
    {
        // Stages cache geometry-dependent state in build(), so the plan is
        // built for this solve and released after it — the same per-solve
        // lifecycle a standalone run gets from setup_pass/teardown_pass.
        host->build_plan(this->plan());
        host_registered_ = true;
        host_ctx = &host->context();
        parent_loop = host_ctx->loop;
        host_ctx->loop.status = &this->mutable_outer_status();
        host_ctx->loop.metrics = &this->metrics_;
        this->metrics_ = ConvergenceMetrics{};
    }
    else
    {
        setup_pass(frame);
    }
    const ATV::detail::ScopeExit restore_loop([host_ctx, parent_loop] {
        if (host_ctx)
            host_ctx->loop = parent_loop;
    });
    const ATV::detail::ScopeExit release_host_plan([this] { release_host_plan_(); });

    const auto loop_start = LogClock::now();
    int executed = 0;
    for (iter_ = 0; iter_ < budget; ++iter_)
    {
        // diis_active is (diis_->size() >= 2) AFTER the MixStage's step this
        // iteration. DIISMixer::step pushes one
        // pair then trims to max_vectors, so size == min(pushes, max_vectors).
        if (iter_ >= diis_start_ && diis_history_ > 0)
        {
            diis_pairs_ = std::min(diis_pairs_ + 1, diis_history_);
            diis_active_ = (diis_pairs_ >= 2);
        }
        else
        {
            diis_active_ = false;
        }

        mutable_outer_status().reset();
        ++executed;
        if (host)
        {
            host->step_plan(this->plan(), iter_);
            if (this->poll_criteria_(iter_, frame, *host_ctx) != ATV::Verdict::Continue)
                break;
        }
        else
        {
            step_once(iter_);
            if (poll_criteria_(iter_) != ATV::Verdict::Continue)
                break;
        }
    }

    ATV_INFO("[scf] iterations={} loop_ms={:.3f} level_shift_ha={}", executed, elapsed_ms(loop_start), level_shift_);
    if (!host)
    {
        teardown_pass();
    }
    else
    {
        release_host_plan_();
    }
    frame.restore_resolution_window(saved_window);
    return executed;
}

template <typename D>
void MeanFieldMethod<D>::cold_start_(const MeanFieldMethod& source, const Frame& frame, RealMatrix* overlap)
{
    copy_settings_(source);
    Frame whole = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    DriveOpts opts;
    opts.seed_only = true;
    drive_scf_core_(whole, nullptr, opts);
    if (overlap)
        *overlap = std::move(S_);
}

template <typename D>
void MeanFieldMethod<D>::initialize_orbitals_(const internal::IntegralView& ints, const SCFInitialGuess* guess,
                                              internal::RhfSymmetry* symmetry, bool projection_only, bool seed_only)
{
    // Symmetry uses canonical orthogonalization in every block.
    // Ordinary solves switch to the canonical basis only after rank loss.
    n_dropped_ = 0;
    if (symmetry)
    {
        X_ = symmetry->prepare(ints, lindep_threshold_);
        n_dropped_ = n_basis_ - static_cast<int>(X_.shape(1));
        if (guess && (!guess->has_alpha || guess->P_alpha.shape() != S_.shape()))
            throw std::invalid_argument("RHF symmetry requires an AO density for this basis");
    }
    else if (!projection_only)
    {
        X_ = orthogonalizer_(S_, &n_dropped_);
    }

    if (spin_ == SpinType::Generalized)
    {
        seed_spinor_density_(ints, guess);
    }
    else
    {
        seed_density_(ints, guess, seed_only);
        if (symmetry)
            symmetry->check_seed(P_alpha_, S_);
    }
}

template <typename D>
void MeanFieldMethod<D>::drive_scf_core_(Frame& frame, const SCFInitialGuess* guess, const DriveOpts& opts)
{
    if (requested_threads_ > 0)
        omp_set_num_threads(requested_threads_);
    // ── Prologue: per-run assembly ────────────────────────────────────────────
    const cpu::internal::OpenPositions open(frame);

    restricted_ = (spin_ == SpinType::Restricted);
    is_hf_ = (method_ == MeanFieldType::HF);
    if (mpi_ && (!is_hf_ || ri_ != RI::None || coulomb_ != Coulomb::Direct || soscf_))
        throw std::invalid_argument("mpi=true currently requires exact HF without SOSCF or RI/CFMM");
    const bool restricted = restricted_;
    const bool is_hf = is_hf_;

    // KS grids take the atomic radii from Z, and a ghost atom has Z = 0.
    if (!ghost_atoms_.empty() && !is_hf)
    {
        throw std::invalid_argument("MeanFieldMethod::calc_energy: ghost_atoms is non-empty but the "
                                    "method is "
                                    "Kohn-Sham (RKS/UKS) — ghost / counterpoise support is pure HF "
                                    "only in this link. Use RHF/UHF, or clear ghost_atoms.");
    }

    internal::RhfSymmetry* symmetry = nullptr;
    if constexpr (std::is_same_v<D, RHF>)
        symmetry = static_cast<D*>(this)->symmetry_.get();
    const bool projection_only =
        symmetry == nullptr && opts.seed_only && guess == nullptr && prepare_projection_(frame);
    const internal::IntegralView ints =
        projection_only ? integral_view_() : rebuild_integrals_(frame, /*compute_pvp=*/x2c_);
    // x2c-1e: replace the non-relativistic core Hamiltonian with the
    // one-step exact-two-component h^X2C. S / ERI / Fock loop are untouched
    // (two-electron integrals stay non-relativistic by definition of
    // x2c-1e). W was assembled only when x2c=true.
    if (x2c_)
    {
        // RealMatrix is column-major; internal::IntegralWorkspace stores
        // row-major — copy into RealMatrix so the workspace binds cleanly.
        const RealMatrix S = ints_S_;
        const RealMatrix T = ints_T_;
        const RealMatrix V = ints_V_;
        const RealMatrix W = ints_W_;
        const internal::X2cWorkspace x2c_ws(S, T, V, W, internal::kLightSpeedAU);
        ints_Hcore_ = x2c_ws.hcore();
    }

    refuse_unsupported_(ints);
    const int n = ints.n_basis;
    const bool generalized = (spin_ == SpinType::Generalized);

    // Environment: point charges, external field, and C-PCM all have force
    // paths in ScfGradient::compute (embed/field = semi-numerical 1e +
    // classical; C-PCM = vacuum HF terms on the solvent density + fixed-P
    // finite difference of ΔG_el over the rebuilt cavity).
    apply_environment_(ints);
    prepare_solvent_(ints);

    // n-dimensional Hcore (with environment) kept for the GHF n-dim aufbau
    // seed below; the loop members may then be spinor-embedded.
    const RealMatrix& H_ao = ints_Hcore_;

    // Generalized (GHF): the loop members live at spinor dimension 2n. The
    // spin-independent one-electron operators are embedded block-diagonally
    // (S⊗1₂, h⊗1₂ in the blocked [α-rows; β-rows] layout); the AO integrals
    // themselves stay n-dimensional inside the FockStage spinor branch.
    if (generalized)
    {
        S_ = internal::DensityBuilder::spinor_embed(ints.S);
        Hcore_ = internal::DensityBuilder::spinor_embed(H_ao);
    }
    else
    {
        S_ = ints.S;
        Hcore_ = H_ao;
    }
    n_basis_ = n;
    v_nuc_ = ints_V_nuc_;
    diis_pairs_ = 0;
    e_xc_grid_ = 0;
    e_exact_exchange_ = 0;
    int_n_alpha_ = 0;
    int_n_beta_ = 0;

    initialize_orbitals_(ints, guess, symmetry, projection_only, opts.seed_only);
    if (opts.seed_only)
        return;

    // Wire stages after pcm_ is ready so FockStage's non-owning pointer is
    // live for the whole SCF loop.
    ensure_driver_built_();

    if (requested_threads_ > 0)
        cpu::Driver<ATV::scf::Phase>::set_threads(requested_threads_);

    fock_stage_->max_memory_mb_ = max_memory_mb_;
    fock_stage_->mpi_ = mpi_;
    fock_stage_->vv10_ = vv10_;

    bool at_accepted_density = false;
    if constexpr (std::is_same_v<D, RHF>)
    {
        at_accepted_density = pcm_ && solvent_model_ == SolventModel::CPCM && !static_cast<const D*>(this)->periodic();
        (*converged_stage_).reset(&P_alpha_, static_cast<const D*>(this)->density_tol().value_or(0.0));
    }
    else
    {
        at_accepted_density = !pcm_ && (vv10_ || (std::is_same_v<D, RKS> && xc_type_ == xc::XCType::LSDA));
        (*converged_stage_).reset();
    }
    soscf_active_ = false; // per-run SOSCF latch + stepper state
    if (soscf_stepper_)
        (*soscf_stepper_).reset();
    // Retarget the criterion for this run: a loosened threshold for the ASPC
    // corrector (opts.tol_override), else the method's own tol — restoring the
    // old corrector_loop's tolerance behavior without a second criterion.
    const double eff_tol = (opts.tol_override > 0) ? opts.tol_override : tol_;
    double eff_grad = residual_tol_(eff_tol);
    if constexpr (std::is_same_v<D, RHF>)
    {
        // Forces are first order in orbital error even when the energy is
        // stationary. Cartesian g and h shells retain the trace components, and
        // small forces can still drift at a 1e-10 DIIS residual (seen for ZnH2).
        if (opts.forces && !ints.spherical() &&
            std::any_of(ints.shells.begin(), ints.shells.end(), [](const auto& shell) { return shell.l >= 4; }))
            eff_grad = std::min(eff_grad, 1e-11);
    }
    // Tight UHF references need to resolve differences below the absolute
    // 1e-14 cutoff of the bordered solve. Aim for 1e-12 at the squared target.
    const double gram_scale = std::is_same_v<D, UHF> ? std::clamp(1e-12 / (eff_grad * eff_grad), 1., 1e12) : 1.;
    mix_stage_->reset(diis_history_ > 0, diis_start_, std::max(diis_history_, 1), gram_scale);
    // A nearby spin-density seed can leave small open-shell rotations
    // unresolved when the CDIIS Gram modes fall below its absolute 1e-14
    // cutoff. A common scale preserves the Pulay minimizer. Aim for 1e-5
    // at convergence (Gram scale 1e-10), bounded for very tight requests.
    if (std::is_same_v<D, ROHF> && guess && guess->has_alpha && guess->has_beta)
        mix_stage_->restricted_error_scale_ = std::clamp(1e-5 / eff_grad, 1., 1e5);
    converged_stage_->set_tolerances(eff_tol, eff_grad);

    // ── Loop: fock → mix → diagonalize → density → check ──────────────────────
    const int budget = (opts.max_iter > 0) ? opts.max_iter : max_iter_;
    const int executed = run_loop_(frame, opts.nested ? host_runtime_ : nullptr, budget);
    const bool did_converge = this->converged();
    iterations_ = executed; // loop state lives on the Driver (converged()).
    if (!did_converge && opts.unconverged == Unconverged::retry)
        return;
    if (!did_converge && opts.unconverged == Unconverged::refuse)
    {
        // An auxiliary density cannot be continued across the missing step.
        if (opts.nested && xl_alpha_)
        {
            xl_alpha_->reset();
            if (xl_beta_)
                xl_beta_->reset();
        }
        throw std::runtime_error(std::string(static_cast<const D*>(this)->name()) +
                                 ": the SCF did not converge "
                                 "in " +
                                 std::to_string(executed) + " iterations (" + this->stop_reason() +
                                 "), so its energy and gradient are not usable by a parent loop "
                                 "or as forces. Raise max_iter, loosen tol, or change the initial "
                                 "guess, the level shift or the DIIS settings.");
    }

    // ── Epilogue: physical orbitals, wavefunction publish, energy / forces ──
    // DensityStage advances P after the last physical build. Reuse the
    // prepared engines so the reported energy and the frozen reaction
    // field refer to the same accepted density.
    if (at_accepted_density && did_converge && !opts.nested && !opts.forces)
    {
        fock_stage_->build_physical_fock_();
        e_nlc_ = fock_stage_->e_nlc_;
        const auto e =
            internal::mean_field_energy_at_density(restricted, is_hf, Hcore_, F_alpha_, F_beta_, J_, P_alpha_, P_beta_,
                                                   e_xc_grid_, e_exact_exchange_, v_nuc_, e_solvent_, e_pcm_fock_half_);
        e_total_ = e.total;
        e_one_ = e.one_electron;
        e_coulomb_ = e.coulomb;
    }
    if (did_converge)
        canonicalize_converged_(ints);

    publish_determinant_();

    // Geometry-only D4 correction, with its matching gradient leg below and
    // in post-HF forces. D3BJ composes separately beside the method.
    e_disp_ = dispersion_ ? dispersion_->calc_energy(frame) : 0.0;
    e_total_ += e_disp_;

    if (opts.forces)
    {
        compute_gradient_(frame, did_converge);
        publish_forces_(frame, opts.accumulate);
    }
    else if (opts.write_energy)
    {
        const double e_ev = e_total_ * units::kHartreeInEv;
        if (opts.accumulate)
        {
            frame.meta.get(kEnergy) += e_ev;
            frame.meta.get(kEnergyElectronic) += e_ev;
        }
        else
        {
            frame.meta.get(kEnergy) = e_ev;
            frame.meta.get(kEnergyElectronic) = e_ev;
        }
    }
}

// ── Entry points ─────────────────────────────────────────────────────────────

template <typename D>
ATV::electronic::EnergyResult MeanFieldMethod<D>::calc_energy(Frame& frame, const SCFInitialGuess* guess)
{
    refuse_standalone_cpmd(cpmd_, "MeanFieldMethod::calc_energy");
    DriveOpts opts;
    opts.write_energy = true; // Frame-out: the mutating entry always writes.
    opts.forces = false;
    drive_scf_(frame, guess, opts);
    return {e_total_, this->converged(), iterations_};
}

template <typename D>
ATV::electronic::EnergyResult MeanFieldMethod<D>::calc_energy(const Frame& frame, const SCFInitialGuess* guess)
{
    refuse_standalone_cpmd(cpmd_, "MeanFieldMethod::calc_energy");
    // The SCF writes no field, but it moves wrapped atoms while it runs.
    Frame whole(frame);
    DriveOpts opts;
    opts.write_energy = false;
    opts.forces = false;
    drive_scf_(whole, guess, opts);
    return {e_total_, this->converged(), iterations_};
}

template <typename D>
GradientResult MeanFieldMethod<D>::calc_forces(Frame& frame, const SCFInitialGuess* guess)
{
    refuse_standalone_cpmd(cpmd_, "MeanFieldMethod::calc_forces");
    DriveOpts opts;
    opts.write_energy = false;
    opts.forces = true;
    opts.unconverged = Unconverged::refuse;
    drive_scf_(frame, guess, opts);
    return last_grad_;
}

// ── QmEvaluator / EmbeddingEvaluator ──────────────────────────

template <typename D>
std::string MeanFieldMethod<D>::qm_evaluator_name() const
{
    return std::string(static_cast<const D*>(this)->name());
}

template <typename D>
void MeanFieldMethod<D>::prepare(const cpu::BuildContext& /*qm_ctx*/)
{
    // Integrals need geometry at evaluate time; nothing to allocate cold.
}

template <typename D>
void MeanFieldMethod<D>::evaluate(const cpu::LaunchContext& qm_ctx)
{
    if (cpmd_ || xl_bomd_)
    {
        throw std::runtime_error("MeanFieldMethod::evaluate: QM/MM does not support CPMD or "
                                 "XL-BOMD; "
                                 "use a directly mounted method for electronic propagation");
    }
    if (use_predictor_ && qm_ctx.runtime.mc.proposal)
    {
        throw std::runtime_error("MeanFieldMethod::evaluate: the ASPC predictor is MD-only; "
                                 "build the method without set_predictor() for sampling");
    }
    cpu::Runtime* const host = qm_ctx.runtime.exec.runtime;
    if (host_runtime_ && host_runtime_ != host)
        throw std::logic_error("MeanFieldMethod: already nested on another Runtime");
    const ATV::detail::ScopeExit restore_host([this, saved = host_runtime_] { host_runtime_ = saved; });
    host_runtime_ = host;
    DriveOpts opts;
    opts.write_energy = true;
    opts.forces = qm_ctx.forces_requested && qm_ctx.runtime.exec.forces_requested;
    opts.nested = host != nullptr;
    opts.apply_aspc = !(qm_ctx.runtime.exec.initializing_forces || qm_ctx.runtime.exec.trial_evaluation);
    opts.warm_start = opts.apply_aspc || qm_ctx.runtime.opt.line_search_trial;
    // Standalone-style overwrite of energy/forces on the private QM frame
    // (couplings pre-zero the channels).
    opts.accumulate = false;
    drive_scf_(qm_ctx.frame, /*guess=*/nullptr, opts);
    if (!this->converged())
        throw std::runtime_error("MeanFieldMethod::evaluate: QM SCF did not converge (" + this->stop_reason() + ")");

    // Mulliken charges [e] onto the private QM frame when a density exists.
    if (det_sp_ && ints_n_basis_ > 0)
    {
        const auto charges = cpu::mulliken_charge(integral_view_(), det_sp_->density_total());
        StorageReal* __restrict q = qm_ctx.frame.span(kAtom_charge);
        const int n = qm_ctx.frame.nlocal();
        const int nc = static_cast<int>(charges.size());
        for (int i = 0; i < n && i < nc; ++i)
            q[i] = static_cast<StorageReal>(charges[static_cast<std::size_t>(i)]);
    }
}

template <typename D>
void MeanFieldMethod<D>::reset_history()
{
    aspc_alpha_.reset();
    aspc_beta_.reset();
    use_predictor_ = false;
    clear_density_history_();
}

template <typename D>
void MeanFieldMethod<D>::clear_density_history_()
{
    has_last_density_ = false;
    if (aspc_alpha_)
        aspc_alpha_->reset();
    if (aspc_beta_)
        aspc_beta_->reset();
    // XL / CPMD state is owned by AIMD wrappers; clear any residual seed flags
    // that would warm-start a second evaluate after reset.
    xl_alpha_.reset();
    xl_beta_.reset();
    cpmd_alpha_.reset();
    cpmd_beta_.reset();
}

template <typename D>
void MeanFieldMethod<D>::match_history_(const Frame& frame)
{
    const int* z = frame.span(kAtom_atomic_number);
    std::vector<int> nuclei(z, z + frame.nlocal());
    if (nuclei == history_nuclei_)
        return;
    history_nuclei_ = std::move(nuclei);
    has_last_density_ = false;
    for (const auto* history : {&aspc_alpha_, &aspc_beta_})
    {
        if (*history)
            (*history)->reset();
    }
    for (auto* history : {&xl_alpha_, &xl_beta_})
    {
        if (*history)
            (*history)->reset();
    }
}

// The members defined in this file and in the header; each mean_field_*.cpp instantiates its own.
template class MeanFieldMethod<RHF>;
template class MeanFieldMethod<ROHF>;
template class MeanFieldMethod<UHF>;
template class MeanFieldMethod<GHF>;
template class MeanFieldMethod<RKS>;
template class MeanFieldMethod<UKS>;
template class MeanFieldMethod<ROKS>;

} // namespace ATV::cpu::scf
