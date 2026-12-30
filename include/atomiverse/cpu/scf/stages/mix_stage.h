/// @file cpu/scf/stages/mix_stage.h
/// @brief cpu::scf::MixStage — the `scf::Phase::mix` stage component: DIIS
///        physical error + Fock extrapolation + level shift, with private history.
///
/// Wraps the shipping internal helpers `linalg::internal::DIISMixer::error`,
/// `linalg::internal::DIISMixer` and `internal::apply_level_shift` behind a
/// `cpu::Component` bound at `scf::Phase::mix`. State flows through named
/// constructor references (const& reads, & writes). Build the DIIS error
/// from the UNSHIFTED Fock, extrapolate F in Fock space (dual channel when
/// unrestricted, single channel when restricted), then apply the
/// Saunders–Hillier level shift.
///
/// The DIIS subspace history is a private accelerator state of this component
/// (the `DIISMixer` circular slots); `reset()` clears it at each run start. Its
/// per-iteration history/small-solve allocation in `launch()` is the documented allocation
/// exception — no other fixed-buffer allocation happens in `launch()`.
///
/// DIIS: Pulay, Chem. Phys. Lett. 73, 393 (1980); J. Comp. Chem. 3, 556 (1982).
/// Level shift: Saunders & Hillier, Int. J. Quantum Chem. 7, 699 (1973).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/ediis_adiis.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"
#include "atomiverse/cpu/scf/scf_enums.h"

namespace ATV::cpu::scf
{

/// @brief SCF `mix` stage: DIIS error, Fock extrapolation and level shift.
class MixStage : public cpu::Component
{
  public:
    /// @brief Wire the mix stage to the method driver's iteration state.
    /// @param restricted       True drives a single (alpha) spin channel; false
    ///                         drives both alpha and beta.
    /// @param use_diis         Enable DIIS extrapolation (gates every mixer
    ///                         family, EDIIS/ADIIS included).
    /// @param diis_start_iter  First iteration index at which mixing activates.
    /// @param diis_max_vectors Maximum stored iterates in any mixer history.
    /// @param level_shift      Virtual-orbital level shift lambda [Hartree];
    ///                         Restricted: |lambda|<=1e-4 is a no-op; unrestricted:
    ///                         2*|lambda|<=1e-4 (shared-spin source gate).
    /// @param mixer_kind Mixer family: CDIIS or the EDIIS/ADIIS far-field
    ///                         mixers with permanent escalation to CDIIS.
    /// @param mixer_switch_tol max|DIIS error| threshold (dimensionless) below
    ///                         which an EDIIS/ADIIS run switches to CDIIS —
    ///                         permanently for the rest of the run.
    /// @param soscf            Second-order SCF escalation enabled: once the
    ///                         latch fires, this stage still builds the DIIS
    ///                         error (the convergence criterion reads it) but
    ///                         skips extrapolation AND the level shift — the
    ///                         CIAH Newton step owns convergence from there.
    /// @param soscf_start      max|DIIS error| threshold (dimensionless)
    ///                         below which SOSCF activates permanently for
    ///                         the run; <= 0 activates at the earliest
    ///                         eligible iteration. Activation is gated to
    ///                         iteration >= 1 either way: iteration 0 must
    ///                         run the Roothaan diagonalization once so the
    ///                         coefficients are synchronized with a
    ///                         density-only initial guess before Newton
    ///                         rotations act on them.
    /// @param S                Overlap matrix (dimensionless), n x n [read].
    /// @param X                Supplied orthogonalization transform, n x r
    ///                         [read].
    /// @param P_alpha          Alpha density matrix [read].
    /// @param P_beta           Beta density matrix [read].
    /// @param iter             Current SCF iteration index [read].
    /// @param energy           Running SCF total energy [Hartree] [read] —
    ///                         the EDIIS E_i channel. NOTE: the loop computes
    ///                         the energy in the density stage, so at mix time
    ///                         density (one-iteration lag), which is acceptable
    ///                         far from convergence, where EDIIS is used.
    /// @param F_alpha          Alpha Fock matrix [Hartree], in/out [write].
    /// @param F_beta           Beta Fock matrix [Hartree], in/out [write].
    /// @param err_alpha        Alpha DIIS error matrix, output [write].
    /// @param err_beta         Beta DIIS error matrix, output [write].
    /// @param soscf_active     SOSCF activation latch [write]: set true (and
    ///                         never cleared within a run) once the
    ///                         activation condition holds; the diagonalize
    ///                         stage reads it to route to the CIAH stepper.
    ///                         Owned and reset per run by the method driver.
    MixStage(bool restricted, bool use_diis, int diis_start_iter, int diis_max_vectors, double level_shift,
             MixerKind mixer_kind, double mixer_switch_tol, bool soscf, double soscf_start, const RealMatrix& S,
             const RealMatrix& X, const RealMatrix& P_alpha, const RealMatrix& P_beta, const int& iter,
             const double& energy, RealMatrix& F_alpha, RealMatrix& F_beta, RealMatrix& err_alpha, RealMatrix& err_beta,
             bool& soscf_active)
        : restricted_(restricted), use_diis_(use_diis), diis_start_iter_(diis_start_iter),
          diis_max_vectors_(diis_max_vectors), level_shift_(level_shift), mixer_kind_(mixer_kind),
          mixer_switch_tol_(mixer_switch_tol), soscf_(soscf), soscf_start_(soscf_start), S_(S), X_(X),
          P_alpha_(P_alpha), P_beta_(P_beta), iter_(iter), energy_(energy), F_alpha_(F_alpha), F_beta_(F_beta),
          err_alpha_(err_alpha), err_beta_(err_beta), soscf_active_(soscf_active), diis_(diis_max_vectors, 0, 0),
          ediis_(diis_max_vectors), adiis_(diis_max_vectors)
    {
    }

    /// @brief Component identity.
    /// @return The literal "scf_mix_stage".
    [[nodiscard]] std::string name() const override { return "scf_mix_stage"; }

    /// @brief Default binding: `scf::Phase::mix` @ 0.
    /// @return Single binding placing this at the SCF mix phase.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::scf::Phase::mix, 0)};
    }

    /// @brief Reserve fixed product scratch before iteration.
    /// @param ctx Build context (unused; shapes are wired by reference).
    void build(const cpu::BuildContext& ctx) override
    {
        (void)ctx;
        diis_.prepare(S_.shape(0), X_.shape(1));
        err_alpha_.resize({X_.shape(1), X_.shape(1)});
        if (!restricted_ || restricted_error_scale_ != 1.)
            err_beta_.resize(err_alpha_.shape());
        if (internal::level_shift_active(level_shift_, !restricted_))
        {
            shift_output_.resize(S_.shape());
            shift_product_.resize(S_.shape());
            if (restricted_)
                shift_density_.resize(S_.shape());
        }
    }

    /// @brief DIIS error + Fock-space extrapolation + level shift, in place.
    /// @param ctx Launch context; work runs only at `scf::Phase::mix`.
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Clear every mixer history + the escalation latch (called once
    ///        per run start).
    void reset() { reset(use_diis_, diis_start_iter_, diis_max_vectors_); }

  private:
    template <typename Derived>
    friend class MeanFieldMethod;

    // The driver keeps registered stages across runs, but controls are mutable.
    void reset(bool enabled, int start, int depth, double gram_scale = 1.)
    {
        diis_ = linalg::internal::DIISMixer(depth, 0, 0, gram_scale);
        restricted_error_scale_ = 1.;
        use_diis_ = enabled;
        diis_start_iter_ = start;
        if (S_.size() && X_.size())
            diis_.prepare(S_.shape(0), X_.shape(1));
        if (depth != diis_max_vectors_)
        {
            ediis_ = internal::EDIISMixer(depth);
            adiis_ = internal::ADIISMixer(depth);
            diis_max_vectors_ = depth;
        }
        else
        {
            ediis_.reset();
            adiis_.reset();
        }
        switched_ = false;
    }

    double restricted_error_scale_ = 1.; ///< Common scale for the single-channel CDIIS history only.
    bool restricted_;
    bool use_diis_;
    int diis_start_iter_;
    int diis_max_vectors_;
    double level_shift_;
    MixerKind mixer_kind_;
    double mixer_switch_tol_;
    bool soscf_;         ///< SOSCF escalation enabled for this run.
    double soscf_start_; ///< max|DIIS err| activation threshold; <=0 ⇒ iter 0.

    const RealMatrix& S_;
    const RealMatrix& X_;
    const RealMatrix& P_alpha_;
    const RealMatrix& P_beta_;
    const int& iter_;
    const double& energy_;

    RealMatrix& F_alpha_;
    RealMatrix& F_beta_;
    RealMatrix& err_alpha_;
    RealMatrix& err_beta_;
    bool& soscf_active_; ///< SOSCF latch (method-owned; write-once per run).

    linalg::internal::DIISMixer diis_; ///< Private CDIIS subspace history.
    internal::EDIISMixer ediis_;       ///< Far-field EDIIS history (F, D, E).
    internal::ADIISMixer adiis_;       ///< Far-field ADIIS history (F, D).
    RealMatrix shift_output_;          ///< Exchanged with each shifted Fock.
    RealMatrix shift_product_;         ///< Reusable S D_occ level-shift product.
    RealMatrix shift_density_;         ///< Restricted occupancy-one density scratch.
    bool switched_ = false;            ///< Permanent EDIIS/ADIIS→CDIIS latch.
};

} // namespace ATV::cpu::scf
