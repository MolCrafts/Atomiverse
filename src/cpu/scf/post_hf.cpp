#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/post_hf.cpp
/// @brief Post-HF entry points. Algorithms stay in the internal packs
///        (mp2.kernel, CCSD.kernel / ccsd_t, CASCI/CASSCF, NEVPT). This file
///        only moves the dispatch off MeanFieldMethod.

#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/dmet.h"
#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "atomiverse/cpu/scf/post_hf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/scf/internal/casci_gradient.h"
#include "atomiverse/cpu/scf/internal/casci_pack.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/casscf_gradient.h"
#include "atomiverse/cpu/scf/internal/ccsd_lambda.h"
#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"
#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
#include "atomiverse/cpu/scf/internal/cvs_eom_ip.h"
#include "atomiverse/cpu/scf/internal/dispersion.h"
#include "atomiverse/cpu/scf/internal/eom_cc2_pack.h"
#include "atomiverse/cpu/scf/internal/eom_ea_ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/eom_ee_singlet.h"
#include "atomiverse/cpu/scf/internal/eom_sf_ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/fci_pack.h"
#include "atomiverse/cpu/scf/internal/mp2_density.h"
#include "atomiverse/cpu/scf/internal/mp2_gradient.h"
#include "atomiverse/cpu/scf/internal/mp2_pack.h"
#include "atomiverse/cpu/scf/internal/mp3_pack.h"
#include "atomiverse/cpu/scf/internal/mp4_pack.h"
#include "atomiverse/cpu/scf/internal/nevpt2_pack.h"
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include "atomiverse/cpu/scf/internal/ueom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/ueom_ip.h"
#include "atomiverse/cpu/scf/methods.h"

namespace ATV::cpu::scf
{
namespace
{

// The PT2 correction is not stationary with respect to CAS orbital rotations.
constexpr double nevpt2_orbital_tol = 1e-10;

void refuse_ks(MeanFieldType method, const char* entry)
{
    if (method == MeanFieldType::KS)
    {
        throw std::invalid_argument(std::string(entry) + ": a Kohn–Sham reference is refused. CC, CI, CAS, and MP3/MP4 "
                                                         "take a Hartree–Fock mean field. The explicit KS product is "
                                                         "MP2 on RKS (double hybrid), not this entry.");
    }
}

template <typename Method>
void require_eom_reference(const CCSD<Method>& cc, const Method& mf, const char* channel)
{
    if (cc.pno_threshold())
        throw std::invalid_argument("PNO-CCSD supports ground-state energies only");
    if (cc.frozen() != 0)
        throw std::invalid_argument(std::string(channel) + " requires all-electron CCSD (frozen=0)");
    if constexpr (std::is_same_v<Method, RHF>)
    {
        if (mf.periodic())
            throw std::invalid_argument(std::string(channel) + " requires molecular RHF");
    }
    if (mf.density_fitting() != RI::None || mf.coulomb() != Coulomb::Direct || !mf.ecp().empty())
        throw std::invalid_argument(std::string(channel) + " requires molecular all-electron HF with exact integrals");
}

void write_gradient(Frame& frame, const GradientResult& gr)
{
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    const int natm = frame.nlocal();
    for (int A = 0; A < natm; ++A)
    {
        fx[A] = gr.forces(A, 0);
        fy[A] = gr.forces(A, 1);
        fz[A] = gr.forces(A, 2);
    }
    frame.meta.get(kEnergy) = gr.energy;
}

// Differentiate the full energy in Hartree. Both signs start from the same
// reference geometry, giving O(h²) truncation error in the gradient [Ha/Bohr].
template <typename Energy>
xt::xtensor<double, 2> central_energy_gradient(const Frame& frame, Energy energy)
{
    constexpr double step_bohr = 1e-4;
    constexpr double step = step_bohr * units::kBohrInAngstrom;
    Frame displaced(frame);
    const auto n_atoms = static_cast<std::size_t>(frame.nlocal());
    xt::xtensor<double, 2> gradient = xt::zeros<double>({n_atoms, std::size_t{3}});
    for (std::size_t atom = 0; atom < n_atoms; ++atom)
    {
        std::size_t axis = 0;
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const double center = frame.span(key)[atom];
            displaced.span(key)[atom] = center + step;
            const double plus = energy(displaced);
            displaced.span(key)[atom] = center - step;
            gradient(atom, axis++) = (plus - energy(displaced)) / (2.0 * step_bohr);
            displaced.span(key)[atom] = center;
        }
    }
    return gradient;
}

template <typename Method, typename Input>
void drive_converged(Method& mf, Input& frame, const SCFInitialGuess* guess, const char* entry)
{
    mf.calc_energy(frame, guess);
    if (!mf.converged())
    {
        throw std::invalid_argument(std::string(entry) + ": SCF reference did not converge — refusing to compute a "
                                                         "correlation correction on a non-stationary determinant "
                                                         "(no fallback)");
    }
}

/// One plan operation per CC amplitude phase.
template <class Cycle>
class AmpStage : public cpu::Component
{
  public:
    enum class Kind
    {
        Update,
        Mix,
        Energy,
        Check
    };

    AmpStage(std::unique_ptr<Cycle>* cycle, const internal::AmplitudeIteration& controls, Kind kind, const char* prefix,
             const char* who)
        : cycle_(cycle), controls_(controls), kind_(kind), prefix_(prefix), who_(who)
    {
    }

    [[nodiscard]] std::string name() const override
    {
        const char* tail = "update";
        switch (kind_)
        {
        case Kind::Update:
            tail = "update";
            break;
        case Kind::Mix:
            tail = "mix";
            break;
        case Kind::Energy:
            tail = "energy";
            break;
        case Kind::Check:
            tail = "check";
            break;
        }
        return std::string(prefix_) + "_" + tail;
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        // Bound to one phase, so the runtime only calls this on that phase.
        if (!cycle_ || !*cycle_)
            throw std::runtime_error(std::string(who_) + ": amplitude cycle is not open");
        Cycle& cycle = **cycle_;
        if (kind_ == Kind::Update)
        {
            cycle.update();
            return;
        }
        if (kind_ == Kind::Mix)
        {
            cycle.mix();
            return;
        }
        if (kind_ == Kind::Energy)
        {
            cycle.energy();
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error(std::string(who_) + ": check stage has no ConvergenceMetrics");
        const double ha = cycle.e_scf + cycle.e_corr;
        ctx.runtime.loop.metrics->energy = ha * units::kHartreeInEv;
        ctx.runtime.loop.metrics->residual = cycle.residual();
        if constexpr (std::is_same_v<Cycle, CcsdSpatialCycle>)
        {
            // Re-evaluate the mixed amplitudes only for a candidate final step.
            // The published increment still describes the step entering the mix.
            if (cycle.has_domains() && cycle.residual() < controls_.tol())
                cycle.update();
        }
        if constexpr (std::is_same_v<Cycle, internal::UccsdCycle>)
        {
            ctx.runtime.loop.metrics->energy_change = cycle.energy_change * units::kHartreeInEv;
            // A small incoming step need not imply a small residual after
            // Pulay extrapolation. Check both before the criterion votes.
            if (cycle.residual() < controls_.tol())
            {
                const double incoming = cycle.residual();
                cycle.update();
                ctx.runtime.loop.metrics->residual = std::max(incoming, cycle.residual());
            }
        }
    }

  private:
    std::unique_ptr<Cycle>* cycle_ = nullptr;
    const internal::AmplitudeIteration& controls_;
    Kind kind_ = Kind::Update;
    const char* prefix_ = "ccsd";
    const char* who_ = "cpu::scf::CCSD";
};

/// @brief Judge the increment and the method-specific convergence requirements.
template <class Cycle>
class AmplitudeConverged : public cpu::Criterion
{
  public:
    AmplitudeConverged(const internal::AmplitudeIteration& controls, const char* name,
                       const std::unique_ptr<Cycle>& cycle)
        : controls_(controls), name_(name), cycle_(cycle)
    {
    }

    void set_energy_check(bool enabled) { check_energy_ = enabled; }
    [[nodiscard]] std::string name() const override { return name_; }

    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    ATV::Verdict verdict(const cpu::LoopState& state) override
    {
        if (!(state.metrics.residual < controls_.tol()))
            return ATV::Verdict::Continue;
        if ((std::is_same_v<Cycle, internal::UccsdCycle> || check_energy_) &&
            !(state.metrics.energy_change < 1e-12 * units::kHartreeInEv))
            return ATV::Verdict::Continue;
        if constexpr (std::is_same_v<Cycle, CcsdSpatialCycle>)
        {
            if (cycle_ && cycle_->has_domains())
            {
                const auto [r1, r2] = cycle_->projected_residual();
                if (!(cycle_->residual() < controls_.tol() && r1 < 1e-10 && r2 < 1e-10))
                    return ATV::Verdict::Continue;
            }
        }
        return ATV::Verdict::Converged;
    }

  private:
    const internal::AmplitudeIteration& controls_;
    const char* name_ = "ccsd_amplitude";
    const std::unique_ptr<Cycle>& cycle_;
    bool check_energy_ = false;
};

// Re-evaluate the extrapolated amplitudes. The unmixed update writes
// scratch but leaves the accepted iterate intact.
double right_increment(CcsdSpatialCycle& cycle)
{
    cycle.update();
    double sum = 0;
    for (std::size_t k = 0; k < cycle.t1.size(); ++k)
    {
        sum += cycle.err[k] * cycle.err[k];
    }
    for (int i = 0; i < cycle.no; ++i)
    {
        for (int a = 0; a < cycle.nv; ++a)
        {
            for (int j = 0; j <= i; ++j)
            {
                for (int b = 0; b < (i == j ? a + 1 : cycle.nv); ++b)
                {
                    const double d = cycle.t2new(i, j, a, b) - cycle.t2(i, j, a, b);
                    sum += d * d;
                }
            }
        }
    }
    return std::sqrt(sum);
}

class LambdaUpdate final : public cpu::Component
{
    internal::CcsdLambda& cycle_;
    xt::xtensor<double, 2> singles_;
    xt::xtensor<double, 4> doubles_;
    std::optional<internal::CcAmplitudeDiis> diis_;

  public:
    LambdaUpdate(internal::CcsdLambda& cycle, const CcsdSpatialCycle& right, int history)
        : cycle_(cycle), singles_(right.t1), doubles_(right.t2)
    {
        if (history > 0)
            diis_.emplace(history);
    }
    [[nodiscard]] std::string name() const override { return "ccsd_lambda_update"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        ctx.runtime.loop.metrics->residual = cycle_.update(singles_, doubles_);
    }
    void mix() { cycle_.mix(singles_, doubles_, diis_ ? &*diis_ : nullptr); }
};

class LambdaIteration final : public cpu::Driver<ATV::cc::Phase>
{
    bool uses_electronic_frame() const override { return true; }
    bool phase_wants_forces(ATV::cc::Phase /*phase*/) const override { return false; }
    void validate_components() const override {}

  public:
    double solve(Frame& frame, LambdaUpdate& update, cpu::Criterion& criterion, int cap)
    {
        on(ATV::cc::Phase::update).add_ref(update);
        add_criterion_ref(criterion);
        set_serial_on_replica();
        build();
        setup_pass(frame);
        try
        {
            for (int it = 0; it < cap; ++it)
            {
                mutable_outer_status().reset();
                step_once(it);
                if (poll_criteria_(it) != ATV::Verdict::Continue)
                    break;
                if (it + 1 < cap)
                    update.mix();
            }
            if (!converged())
                throw std::invalid_argument("CCSD: Lambda did not converge");
        }
        catch (...)
        {
            teardown_pass();
            throw;
        }
        const double norm = metrics().residual;
        teardown_pass();
        return norm;
    }
};

/// One plan op per CASSCF macro phase. Math is `CasscfCycle`.
class McStage : public cpu::Component
{
  public:
    enum class Kind
    {
        Rotate,
        Casci,
        Gradient,
        Check
    };

    McStage(std::unique_ptr<CasscfCycle>* cycle, Kind kind) : cycle_(cycle), kind_(kind) {}

    [[nodiscard]] std::string name() const override
    {
        switch (kind_)
        {
        case Kind::Rotate:
            return "casscf_rotate";
        case Kind::Casci:
            return "casscf_casci";
        case Kind::Gradient:
            return "casscf_gradient";
        case Kind::Check:
            return "casscf_check";
        }
        throw std::logic_error("cpu::scf::CASSCF: unknown stage");
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        if (!cycle_ || !*cycle_)
            throw std::runtime_error("cpu::scf::CASSCF: orbital cycle is not open");
        CasscfCycle& cycle = **cycle_;
        if (kind_ == Kind::Rotate)
        {
            cycle.rotate();
            return;
        }
        if (kind_ == Kind::Casci)
        {
            cycle.casci();
            return;
        }
        if (kind_ == Kind::Gradient)
        {
            cycle.gradient();
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error("cpu::scf::CASSCF: check stage has no ConvergenceMetrics");
        ctx.runtime.loop.metrics->energy = cycle.e_cas * units::kHartreeInEv;
        if (cycle.bfgs)
        {
            ctx.runtime.loop.metrics->residual = cycle.bfgs->gradient_norm;
            ctx.runtime.loop.metrics->energy_change = cycle.bfgs->energy_change * units::kHartreeInEv;
        }
        else
        {
            ctx.runtime.loop.metrics->residual = cycle.residual();
        }
    }

  private:
    std::unique_ptr<CasscfCycle>* cycle_ = nullptr;
    Kind kind_ = Kind::Rotate;
};

/// Single-state RHF uses max |g|. Open shells use the packed norm. Ensembles and PT2 also need stable energy
/// and active density.
class OrbitalGradientConverged : public cpu::Criterion
{
  public:
    explicit OrbitalGradientConverged(const std::unique_ptr<CasscfCycle>& cycle) : cycle_(cycle) {}

    void set_tolerance(double tol) { tol_ = tol; }

    [[nodiscard]] std::string name() const override { return "casscf_orbital"; }

    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    ATV::Verdict verdict(const cpu::LoopState& state) override
    {
        if (cycle_->rejected)
            return ATV::Verdict::Continue;
        if (!cycle_->bfgs && !cycle_->weights.empty() && !cycle_->pairs.empty() &&
            !(cycle_->energy_change < 1e-12 && cycle_->density_change < 3 * tol_))
            return ATV::Verdict::Continue;
        if (cycle_->bfgs && !cycle_->pairs.empty())
        {
            const auto& bfgs = *cycle_->bfgs;
            if (!(bfgs.energy_change < bfgs.energy_tol && bfgs.density_change < 3 * tol_))
                return ATV::Verdict::Continue;
        }
        if (state.metrics.residual < tol_)
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    double tol_ = 0.0;
    const std::unique_ptr<CasscfCycle>& cycle_;
};

} // namespace

template <typename Method>
MP2<Method>::MP2(Method& mf) : mf_(&mf)
{
}

template <typename Method>
MP2Result MP2<Method>::calc_energy(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native, guess); });
    Method& mf = *mf_;
    if (mf.method_ == MeanFieldType::KS && mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("MP2::calc_energy: Kohn–Sham MP2 is only the restricted "
                                    "double-hybrid path "
                                    "(RKS). UKS and ROKS are not that product — use RKS or an HF "
                                    "reference.");
    }
    if (mf.spin_ == SpinType::Generalized &&
        (mf.density_fitting() != RI::None || !mf.ecp().empty() || mf.mom() != MomStyle::Off))
        throw std::invalid_argument("GMP2 requires an unfitted all-electron Aufbau GHF reference");
    drive_converged(mf, frame, guess, "MP2::calc_energy");
    const auto* cached_jk = mf.post_hf_coulomb_cache_();
    if (mf.density_fitting() == RI::None && !cached_jk)
        mf.materialize_eri_();
    if ((mf.spin_ == SpinType::Unrestricted || mf.spin_ == SpinType::RestrictedOpen) && frozen_ != 0)
    {
        throw std::invalid_argument("MP2::calc_energy: frozen-core UMP2/ROMP2 is not supported — set "
                                    "frozen=0, or use closed-shell RHF.");
    }
    MP2Result result{};
    if (mf.density_fitting() != RI::None && mf.spin_ == SpinType::Unrestricted)
    {
        result = ri_ump2_energy(mf.integral_view_(), mf.determinant(), mf.energy(), mf.post_hf_fitted_pairs_(),
                                os_scale_, ss_scale_);
    }
    else if (mf.density_fitting() != RI::None)
    {
        if (mf.spin_ != SpinType::Restricted)
            throw std::invalid_argument("MP2::calc_energy: RI-MP2 requires a restricted or UHF reference.");
        result = ri_mp2_energy(mf.integral_view_(), mf.determinant(), mf.energy(), mf.post_hf_fitted_pairs_(), frozen_,
                               os_scale_, ss_scale_);
    }
    else if (mf.spin_ == SpinType::Generalized)
    {
        result = internal::gmp2_energy(mf.integral_view_(), mf.determinant(), mf.energy(), cached_jk);
    }
    else if (mf.spin_ == SpinType::RestrictedOpen)
    {
        result = romp2_energy(mf.integral_view_(), mf.determinant(), mf.F_alpha_uncoupled_, mf.F_beta_uncoupled_,
                              mf.energy(), os_scale_, ss_scale_, cached_jk, semicanonical_);
    }
    else if (mf.spin_ == SpinType::Unrestricted)
    {
        result = ump2_energy(mf.integral_view_(), mf.determinant(), mf.energy(), os_scale_, ss_scale_, cached_jk);
    }
    else
    {
        result =
            mp2_energy(mf.integral_view_(), mf.determinant(), mf.energy(), frozen_, os_scale_, ss_scale_, cached_jk);
    }
    frame.meta.get(kEnergy) = result.e_tot * units::kHartreeInEv;
    return result;
}

template <typename Method>
MP2DensityResult MP2<Method>::calc_density(Frame& frame, int order, const SCFInitialGuess* guess)
    requires(std::is_same_v<Method, RHF> || std::is_same_v<Method, UHF>)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](Frame& native) { return calc_density(native, order, guess); });
    }
    Method& mf = *mf_;
    if (order != 1 && order != 2)
        throw std::invalid_argument("MP2::calc_density: order must be 1 or 2");
    if (mf.density_fitting() != RI::None || frozen_ != 0 || os_scale_ != 1. || ss_scale_ != 1. ||
        mf.mom() != MomStyle::Off)
    {
        throw std::invalid_argument(
            "MP2::calc_density requires canonical all-electron HF without RI, MOM or spin scaling");
    }
    if constexpr (std::is_same_v<Method, RHF>)
    {
        if (mf.periodic())
            throw std::invalid_argument("MP2::calc_density requires a molecular reference");
    }
    drive_converged(mf, frame, guess, "MP2::calc_density");
    const auto& det = mf.determinant();
    using Spin = SlaterDeterminant::Spin;
    for (auto spin : {Spin::alpha, Spin::beta})
    {
        const auto& occupations = det.occupations(spin);
        for (std::size_t i = 0; i < occupations.size(); ++i)
        {
            if (occupations(i) != (i < static_cast<std::size_t>(det.n_electrons(spin)) ? 1. : 0.))
                throw std::invalid_argument("MP2::calc_density requires integer Aufbau occupations");
        }
    }
    // The densest BLAS panel spans three AO axes. Check before n^4 allocation.
    const auto n = det.coefficients(Spin::alpha).shape(0);
    if (n == 0 || n > std::numeric_limits<int>::max() / n / n ||
        n > std::numeric_limits<std::size_t>::max() / sizeof(double) / n / n / n)
        throw std::overflow_error("MP2::calc_density: AO dimensions exceed dense tensor limits");
    const auto* cache = mf.post_hf_coulomb_cache_();
    if (!cache)
        mf.materialize_eri_();
    auto result = internal::mp2_density(mf.integral_view_(), det, mf.energy(), order, cache);
    frame.meta.get(kEnergy) = result.energy.e_tot * units::kHartreeInEv;
    return result;
}

template <typename Method>
GradientResult MP2<Method>::calc_forces(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_forces(native, guess); });
    Method& mf = *mf_;
    if (mf.method_ == MeanFieldType::KS && mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("MP2::calc_forces: Kohn–Sham MP2 is only the restricted "
                                    "double-hybrid "
                                    "path "
                                    "(RKS). UKS and ROKS are not that product — use RKS or an HF "
                                    "reference.");
    }
    if (mf.density_fitting() != RI::None)
    {
        throw std::invalid_argument("MP2::calc_forces: RI-MP2 gradients are not implemented — use "
                                    "set_density_fitting(RI::None)");
    }
    if (frozen_ != 0)
    {
        throw std::invalid_argument("MP2::calc_forces: frozen-core MP2 "
                                    "gradients are not implemented — set "
                                    "frozen=0");
    }
    if (os_scale_ != 1.0 || ss_scale_ != 1.0)
    {
        throw std::invalid_argument("MP2::calc_forces: spin-component-scaled MP2 gradients are not "
                                    "implemented — keep os_scale=ss_scale=1");
    }

    if constexpr (std::is_same_v<Method, ROHF>)
    {
        if (semicanonical_)
            throw std::invalid_argument("MP2::calc_forces: ROMP2 requires set_semicanonical(false)");
        if (!mf.trial_invariant() || mf.mom() != MomStyle::Off || mf.solvent_eps_ > 0 || !mf.point_charges().empty())
        {
            throw std::invalid_argument("MP2::calc_forces: ROMP2 requires a stationary reference without MOM, "
                                        "orbital propagation, a density predictor, solvent or point charges");
        }

        // Correlation is not stationary in the shared orbitals. Tighten both
        // the center and probes, including the response of the spin denominators.
        const ATV::detail::ScopeExit restore(
            [&mf, tol = mf.tol(), residual = mf.residual_] { mf.set_convergence(tol, residual); });
        mf.set_convergence(std::min(mf.tol(), 1e-12), std::min(mf.residual_tol(), 1e-10));
        const auto center = calc_energy(frame, guess);
        using Spin = SlaterDeterminant::Spin;
        const auto& det = mf.determinant();
        const SCFInitialGuess seed{det.density(Spin::alpha), det.density(Spin::beta), true, true};
        auto gradient = central_energy_gradient(frame, [&](Frame& displaced) {
            ROHF probe{mf.basis(), mf.n_alpha(), mf.n_beta(), mf.charge()};
            probe.copy_settings_(mf);
            probe.central_jk_ = mf.post_hf_coulomb_cache_();
            return MP2<ROHF>{probe}.calc_energy(displaced, &seed).e_tot;
        });
        // The total already includes dispersion at both displaced geometries.
        mf.last_grad_ = GradientResult{FromHartreeBohr{}, std::move(gradient), center.e_tot};
        write_gradient(frame, mf.last_grad_);
        return mf.last_grad_;
    }
    if (mf.spin_ != SpinType::Restricted && mf.spin_ != SpinType::Unrestricted)
        throw std::invalid_argument("MP2::calc_forces: use RHF, UHF or ROHF");

    drive_converged(mf, frame, guess, "MP2::calc_forces");
    mf.materialize_eri_();

    GradientResult gr;
    if (mf.spin_ == SpinType::Unrestricted)
    {
        const MP2Result corr = ump2_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                                           /*os_scale=*/1.0, /*ss_scale=*/1.0);
        gr = internal::ump2_analytic_forces(frame, mf.integral_view_(), mf.determinant(), mf.energy(), corr.e_corr);
    }
    else
    {
        const MP2Result corr = mp2_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                                          /*n_frozen=*/0, /*os_scale=*/1.0, /*ss_scale=*/1.0);
        gr = internal::mp2_analytic_forces(frame, mf.integral_view_(), mf.determinant(), mf.energy(), corr.e_corr);
    }
    internal::add_dispersion_forces(frame, mf.dispersion(), gr);
    mf.last_grad_ = gr;
    write_gradient(frame, gr);
    return gr;
}

template <typename Method>
MP3<Method>::MP3(Method& mf) : mf_(&mf)
{
}

template <typename Method>
MP3Result MP3<Method>::calc_energy(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native, guess); });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "MP3::calc_energy");
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("MP3::calc_energy: closed-shell RMP3 only "
                                    "— use RHF (open-shell MP3 is a "
                                    "follow-up).");
    }
    if (mf.density_fitting() != RI::None)
        throw std::invalid_argument("MP3::calc_energy: RI-MP3 is not implemented — set ri=RI::None");
    drive_converged(mf, frame, guess, "MP3::calc_energy");
    const auto* cached_jk = mf.post_hf_coulomb_cache_();
    if (!cached_jk)
        mf.materialize_eri_();
    const MP3Result result = mp3_energy(mf.integral_view_(), mf.determinant(), mf.energy(), frozen_, cached_jk);
    frame.meta.get(kEnergy) = result.e_tot * units::kHartreeInEv;
    return result;
}

template <typename Method>
MP4<Method>::MP4(Method& mf) : mf_(&mf)
{
}

template <typename Method>
MP4Result MP4<Method>::calc_energy(Frame& frame, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native, guess); });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "MP4::calc_energy");
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("MP4::calc_energy: closed-shell RMP4 only "
                                    "— use RHF (open-shell MP4 is a "
                                    "follow-up).");
    }
    if (mf.density_fitting() != RI::None)
        throw std::invalid_argument("MP4::calc_energy: RI-MP4 is not implemented — set ri=RI::None");
    drive_converged(mf, frame, guess, "MP4::calc_energy");
    mf.materialize_eri_();
    const MP4Result result = mp4_energy(mf.integral_view_(), mf.determinant(), mf.energy(), frozen_);
    frame.meta.get(kEnergy) = result.e_tot * units::kHartreeInEv;
    return result;
}

DMETResult DMET::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    if (rhf_.periodic() || rhf_.density_fitting() != RI::None || rhf_.coulomb() != Coulomb::Direct ||
        rhf_.dispersion() || rhf_.x2c() || !rhf_.point_charges().empty() ||
        rhf_.external_field() != std::array<double, 3>{} || rhf_.solvent_eps_ != 0 || !rhf_.ecp().empty() ||
        !rhf_.ghost_atoms().empty() || rhf_.exact_exchange().value_or(1.0) != 1.0)
    {
        throw std::invalid_argument("DMET requires isolated all-electron molecular RHF with direct Coulomb, no density "
                                    "fitting and no extra energy terms");
    }
    if (frame.nlocal() == 0)
        throw std::invalid_argument("DMET requires at least one atom");
    drive_converged(rhf_, std::as_const(frame), nullptr, "DMET::calc_energy");
    using Spin = SlaterDeterminant::Spin;
    const auto& det = rhf_.determinant();
    if (rhf_.n_dropped_ || det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta) ||
        !std::ranges::all_of(det.occupations(Spin::alpha), [](double f) { return f == 0 || f == 1; }))
        throw std::invalid_argument("DMET requires full-rank RHF with integral occupations");
    const auto occupied = internal::gather_occupied_columns(det, Spin::alpha);
    return internal::molecular_dmet(frame, rhf_.integral_view_(), rhf_.X_, occupied, rhf_.post_hf_coulomb_cache_());
}

void SelectedCIResult::publish(Frame& frame, double reference_energy)
{
    e_corr = e_tot - reference_energy;
    converged = true;
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = e_tot * units::kHartreeInEv;
}

SelectedCIResult SelectedCI::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    if (rhf_.periodic() || rhf_.density_fitting() != RI::None)
        throw std::invalid_argument("SelectedCI requires molecular exact RHF");
    drive_converged(rhf_, frame, nullptr, "SelectedCI::calc_energy");
    using Spin = SlaterDeterminant::Spin;
    const auto& det = rhf_.determinant();
    const xt::xtensor<double, 2> c = det.coefficients(Spin::alpha);
    const int n = static_cast<int>(c.shape(1));
    if (n > internal::selected_ci_max_orbitals || det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
        throw std::invalid_argument("SelectedCI requires closed shell and <= 56 MOs");
    rhf_.materialize_eri_();
    const auto ints = rhf_.integral_view_();
    const auto h = mo_hcore(ints.Hcore, c, n);
    const auto g = ao2mo_full(ints.ERI, c, n);
    internal::SelectedSpace space(*this, h, g, det.n_electrons(Spin::alpha));
    space.adapt(frame);
    SelectedCIResult result{};
    result.e_tot = space.energy() + ints.V_nuc + rhf_.energy_disp();
    result.residual = space.residual_norm();
    result.macrocycles = space.cycles();
    result.workspace_bytes = space.workspace_bytes();
    result.matvecs = space.matvecs();
    result.alpha = space.alphas();
    result.beta = space.betas();
    result.coefficients = std::move(space.coefficients());
    result.publish(frame, rhf_.energy());
    return result;
}

template <typename Method>
FCI<Method>::FCI(Method& mf) : mf_(&mf)
{
}

template <typename Method>
FCIResult FCI<Method>::calc_energy(Frame& frame, std::optional<int> n_states)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native, n_states); });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "FCI::calc_energy");
    if (mf.spin_ == SpinType::RestrictedOpen)
    {
        throw std::invalid_argument("FCI::calc_energy: an ROHF reference is not supported — the FCI "
                                    "pack "
                                    "requires a closed-shell reference. Use RHF.");
    }
    if (mf.spin_ == SpinType::Generalized)
    {
        throw std::invalid_argument("FCI::calc_energy: a GHF (spinor) reference is not supported — the "
                                    "FCI "
                                    "pack requires a closed-shell reference. Use RHF.");
    }
    drive_converged(mf, frame, nullptr, "FCI::calc_energy");
    mf.materialize_eri_();
    return fci_energy(mf.integral_view_(), mf.determinant(), mf.energy(), n_states.value_or(n_states_));
}

template <typename Method>
CASCI<Method>::CASCI(Method& mf) : mf_(&mf)
{
}

template <typename Method>
CASCIResult CASCI<Method>::calc_energy(Frame& frame, int ncas, int nelecas, std::optional<int> n_states)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](Frame& native) { return calc_energy(native, ncas, nelecas, n_states); });
    }
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CASCI::calc_energy");
    if (mf.spin_ == SpinType::RestrictedOpen)
    {
        throw std::invalid_argument("CASCI::calc_energy: an ROHF reference is "
                                    "not supported — closed-shell "
                                    "CASCI requires RHF.");
    }
    if (mf.spin_ == SpinType::Generalized)
    {
        throw std::invalid_argument("CASCI::calc_energy: a GHF (spinor) reference is not supported — "
                                    "closed-shell CASCI requires RHF.");
    }
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("CASCI::calc_energy: closed-shell RHF "
                                    "reference only — UHF CASCI is not "
                                    "implemented (no fallback). Use RHF.");
    }
    drive_converged(mf, frame, nullptr, "CASCI::calc_energy");
    if (mf.density_fitting() != RI::None || mf.coulomb() == Coulomb::RI)
    {
        return casci_energy(mf.integral_view_(), mf.determinant(), mf.energy(), ncas, nelecas,
                            std::cref(mf.post_hf_fitted_pairs_()), n_states.value_or(n_states_));
    }
    const auto* cached_jk = mf.post_hf_coulomb_cache_();
    if (!cached_jk)
        mf.materialize_eri_();
    return casci_energy(mf.integral_view_(), mf.determinant(), mf.energy(), ncas, nelecas, cached_jk,
                        n_states.value_or(n_states_));
}

template <typename Method>
GradientResult CASCI<Method>::calc_forces(Frame& frame, int ncas, int nelecas)
{
    if constexpr (!std::is_same_v<Method, RHF>)
    {
        throw std::invalid_argument("CASCI forces require RHF");
    }
    else
    {
        if (units::needs_conversion(frame, "electronic"))
        {
            return units::evaluate_in(frame, "electronic",
                                      [&](Frame& native) { return calc_forces(native, ncas, nelecas); });
        }
        auto& mf = *mf_;
        if (mf.periodic() || mf.solvent_eps_ > 0 || mf.x2c() || !mf.ghost_atoms().empty() || !mf.ecp().empty() ||
            mf.density_fitting() != RI::None || mf.coulomb() != Coulomb::Direct || mf.mom() != MomStyle::Off ||
            !mf.point_charges().empty() || mf.dispersion() || mf.external_field() != std::array<double, 3>{} ||
            mf.is_cpmd() || mf.is_xl_bomd() || mf.exact_exchange().value_or(1.0) != 1.0 ||
            angular_convention(mf.basis()) != basis_data::AngularConvention::Cartesian)
            throw std::invalid_argument("CASCI forces require canonical isolated all-electron Cartesian RHF");
        drive_converged(mf, frame, nullptr, "CASCI::calc_forces");
        const auto* cache = mf.post_hf_coulomb_cache_();
        if (!cache)
            mf.materialize_eri_();
        const auto view = mf.integral_view_();
        if (view.has_ecp)
            throw std::invalid_argument("CASCI forces require an all-electron basis");
        const auto& det = mf.determinant();
        CasscfCycle cycle{view, det, mf.energy(), ncas, nelecas, CasscfCycle::FixedOrbitals{cache}};
        cycle.casci();
        internal::ExactJK local;
        if (!cache)
            local.prepare(view, mf.max_memory_mb());
        auto result = internal::casci_gradient(cycle, det, cache ? *cache : local);
        write_gradient(frame, result);
        frame.meta.get(kEnergyElectronic) = result.energy;
        return result;
    }
}

template <typename Method>
struct CASSCF<Method>::Loop
{
    /// Opens one orbital cycle and drops it on every exit, including a throw.
    struct Hold
    {
        Loop* loop = nullptr;

        Hold(Loop& loop_in, const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
             int ncas_in, int nelecas_in, CasscfCycle::Source source, std::span<const double> weights = {})
            : loop(&loop_in)
        {
            loop->cycle = std::make_unique<CasscfCycle>(ints, det, e_scf_ha, ncas_in, nelecas_in, source, weights);
        }

        ~Hold()
        {
            if (loop)
                loop->cycle.reset();
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    std::unique_ptr<CasscfCycle> cycle;
    McStage rotate;
    McStage casci;
    McStage gradient;
    McStage check;
    OrbitalGradientConverged criterion;

    Loop()
        : rotate(&cycle, McStage::Kind::Rotate), casci(&cycle, McStage::Kind::Casci),
          gradient(&cycle, McStage::Kind::Gradient), check(&cycle, McStage::Kind::Check), criterion(cycle)
    {
    }
};

template <typename Method>
CASSCF<Method>::CASSCF(Method& mf, int ncas, int nelecas)
    : mf_(&mf), ncas_(ncas), nelecas_(nelecas), loop_(std::make_unique<Loop>())
{
    if constexpr (std::is_same_v<Method, ROHF>)
    {
        const auto [up, down] = CasscfCycle::active_populations(ncas, nelecas, mf.n_alpha(), mf.n_beta());
        ci_dimension(ncas, up, down);
    }
    else
    {
        if (ncas <= 0)
            throw std::invalid_argument("CASSCF: ncas must be positive");
        if (nelecas < 0 || (nelecas % 2) != 0)
            throw std::invalid_argument("CASSCF: closed-shell CAS requires nonnegative even nelecas");
    }
    this->on(ATV::mc::Phase::rotate).add_ref(loop_->rotate);
    this->on(ATV::mc::Phase::casci).add_ref(loop_->casci);
    this->on(ATV::mc::Phase::gradient).add_ref(loop_->gradient);
    this->on(ATV::mc::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

template <typename Method>
CASSCF<Method>::CASSCF(Method& mf, int ncas, int nelecas, std::vector<double> weights) : CASSCF(mf, ncas, nelecas)
{
    if constexpr (std::is_same_v<Method, ROHF>)
        throw std::invalid_argument("CASSCF: weights require RHF");
    double sum = 0;
    for (double w : weights)
    {
        if (!std::isfinite(w) || w < 0)
            throw std::invalid_argument("CASSCF: weights must be finite and nonnegative");
        sum += w;
    }
    if (std::abs(sum - 1) > 1e-12)
        throw std::invalid_argument("CASSCF: weights must sum to one");
    weights_ = std::move(weights);
}

template <typename Method>
void CASSCF<Method>::set_convergence(double tol)
{
    internal::check_tolerance("CASSCF", tol);
    tol_ = tol;
}

template <typename Method>
void CASSCF<Method>::set_max_iter(int max_iter)
{
    internal::check_max_iter("CASSCF", max_iter);
    max_iter_ = max_iter;
}

template <typename Method>
double CASSCF<Method>::tol() const
{
    if (tol_)
        return *tol_;
    const Method& mf = *mf_;
    return weights_.empty() ? std::max(mf.tol(), 1e-8) : 1e-8;
}

template <typename Method>
// NOLINTNEXTLINE(bugprone-exception-escape): destroying a method while its loop dispatches has to end the program
CASSCF<Method>::~CASSCF()
{
    if (loop_)
        loop_->cycle.reset();
    this->shutdown();
}

template <typename Method>
CASSCF<Method>::PriorEnergy CASSCF<Method>::capture(const Frame& frame)
{
    PriorEnergy prior;
    if (frame.meta.contains(kEnergy.key))
    {
        prior.energy = true;
        prior.energy_v = frame.meta.get(kEnergy);
    }
    if (frame.meta.contains(kEnergyElectronic.key))
    {
        prior.electronic = true;
        prior.electronic_v = frame.meta.get(kEnergyElectronic);
    }
    return prior;
}

template <typename Method>
void CASSCF<Method>::store_energy(Frame& frame, double e_ev, Write write, const PriorEnergy& prior)
{
    if (!frame.meta.contains(kEnergy.key))
        throw std::runtime_error("CASSCF: reference SCF did not publish kEnergy");
    if (write == Write::Accumulate)
    {
        frame.meta.get(kEnergy) = (prior.energy ? prior.energy_v : 0.0) + e_ev;
    }
    else
    {
        frame.meta.get(kEnergy) = e_ev;
    }
    if (!frame.meta.contains(kEnergyElectronic.key))
        return;
    if (write == Write::Accumulate)
    {
        frame.meta.get(kEnergyElectronic) = (prior.electronic ? prior.electronic_v : 0.0) + e_ev;
    }
    else
    {
        frame.meta.get(kEnergyElectronic) = e_ev;
    }
}

/// Curvatures below this are zero within the finite differences [Hartree/rad^2].
constexpr double kCurvatureZero = 1e-5;

template <typename Method>
CASSCFResult CASSCF<Method>::finish(Frame& frame, int executed, int cap, Write write, const PriorEnergy& prior)
{
    if (!this->converged())
    {
        if (loop_->cycle->bfgs)
        {
            throw std::runtime_error("NEVPT2: CASSCF reference did not converge in " + std::to_string(cap) +
                                     " iterations");
        }
        throw std::invalid_argument("CASSCF: orbital gradient did not converge in " + std::to_string(cap) +
                                    " macro iterations (tol=" + std::to_string(tol()) + ").");
    }
    CasscfCycle& cycle = *loop_->cycle;
    executed_ = executed;
    CASSCFResult result{
        cycle.e_cas,         cycle.e_cas - cycle.e_scf,   ncas_,       nelecas_, cycle.ncore, executed, true, {},
        cycle.root_energies, cycle.orbital_gradient_norm, std::nullopt};
    if (!cycle.bfgs && write != Write::Accumulate)
        result.density = cycle.ao_density();
    // Only the standalone energy returns the result to the caller.
    // Displaced lowest roots can switch components of an open-shell multiplet.
    if (write == Write::Overwrite && !std::is_same_v<Method, ROHF>)
    {
        result.lowest_curvature = cycle.lowest_curvature();
        if (result.lowest_curvature && *result.lowest_curvature < -kCurvatureZero)
        {
            ATV_WARN("[casscf] converged to a saddle point (lowest orbital curvature {:.3e} Ha/rad^2), "
                     "not to a minimum; other starting orbitals can give a lower energy",
                     *result.lowest_curvature);
        }
    }
    if (write != Write::None)
        store_energy(frame, result.e_casscf * units::kHartreeInEv, write, prior);
    return result;
}

template <typename Method>
void CASSCF<Method>::require_reference(const char* what) const
{
    const Method& mf = *mf_;
    refuse_ks(mf.method_, what);
    if (mf.spin_ != SpinType::Restricted && mf.spin_ != SpinType::RestrictedOpen)
        throw std::invalid_argument(std::string(what) + ": CASSCF requires an RHF or ROHF reference");
}

template <typename Method>
CASSCFResult CASSCF<Method>::solve(Frame& frame, Write write, int cap, cpu::Context* nested, GradientResult* gradient)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (nested && nested->exec.runtime)
                binding.emplace(*nested->exec.runtime, native);
            return solve(native, write, cap, nested, gradient);
        });
    }
    require_reference("CASSCF::calc_energy");
    const PriorEnergy prior = capture(frame);
    Method& mf = *mf_;
    drive_converged(mf, frame, nullptr, "CASSCF::calc_energy");
    const auto* cache = mf.post_hf_coulomb_cache_();
    if (!cache || !cache->coulomb_cache_screening_bound())
    {
        mf.materialize_eri_();
        cache = nullptr;
    }
    typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(), mf.energy(), ncas_, nelecas_, cache,
                             weights_);
    auto result = iterate(frame, write, cap, nested, prior);
    if (gradient)
    {
        *gradient = internal::casscf_gradient(*loop_->cycle, result.density);
        internal::add_dispersion_forces(frame, mf.dispersion(), *gradient);
        write_gradient(frame, *gradient);
    }
    return result;
}

template <typename Method>
CASSCFResult CASSCF<Method>::iterate(Frame& frame, Write write, int cap, cpu::Context* nested, const PriorEnergy& prior)
{
    loop_->criterion.set_tolerance(tol());
    if (nested)
    {
        const auto executed = static_cast<int>(cpu::Driver<ATV::mc::Phase>::run_nested(*nested, frame, cap));
        return finish(frame, executed, cap, write, prior);
    }
    this->setup_pass(frame);
    try
    {
        int executed = 0;
        for (int it = 0; it < cap; ++it)
        {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        CASSCFResult result = finish(frame, executed, cap, write, prior);
        this->teardown_pass();
        return result;
    }
    catch (...)
    {
        this->teardown_pass();
        throw;
    }
}

template <typename Method>
GradientResult CASSCF<Method>::calc_forces(Frame& frame)
{
    if constexpr (std::is_same_v<Method, ROHF>)
        throw std::invalid_argument("CASSCF forces require RHF");
    if (!weights_.empty())
        throw std::invalid_argument("CASSCF forces require a single unweighted root");
    if (mf_->x2c())
        throw std::invalid_argument("CASSCF forces require a nonrelativistic reference");
    GradientResult gradient;
    solve(frame, Write::None, max_iter(), nullptr, &gradient);
    return gradient;
}

template <typename Method>
CASSCFResult CASSCF<Method>::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    return solve(frame, Write::Overwrite, max_iter(), nullptr);
}

template <typename Method>
CASSCFResult CASSCF<Method>::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    return calc_energy(scratch);
}

template <typename Method>
BigInt CASSCF<Method>::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::CASSCF: nested run has no Runtime");
    if (ctx.exec.forces_requested)
    {
        throw std::invalid_argument("CASSCF: nested forces are unsupported. "
                                    "Call standalone calc_forces(frame) on RHF.");
    }
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter();
    solve(frame, Write::Accumulate, cap, &ctx);
    return executed_;
}

template <typename Method>
NEVPT2<Method>::NEVPT2(Method& mf) : mf_(&mf)
{
}

template <typename Method>
NEVPT2Result NEVPT2<Method>::calc_energy(Frame& frame, int ncas, int nelecas)
{
    CASSCF<Method> reference(*mf_, ncas, nelecas);
    reference.set_convergence(std::max(mf_->tol(), nevpt2_orbital_tol));
    return reference.template perturb<NEVPT2Result>(frame, nevpt2_energy);
}

template <typename Method>
QDNEVPT2<Method>::QDNEVPT2(Method& mf, int ncas, int nelecas, std::vector<double> weights)
    : reference_(mf, ncas, nelecas, std::move(weights))
{
    reference_.set_convergence(nevpt2_orbital_tol);
    reference_.set_max_iter(200);
}

template <typename Method>
QDNEVPT2Result QDNEVPT2<Method>::calc_energy(Frame& frame)
{
    return reference_.template perturb<QDNEVPT2Result>(frame, internal::qd_nevpt2_energy);
}

template <typename Method>
template <typename Result, typename Action>
Result CASSCF<Method>::perturb(Frame& frame, Action contract)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](Frame& native) { return perturb<Result>(native, contract); });
    }
    Method& mf = *mf_;
    refuse_ks(mf.method_, "NEVPT2::calc_energy");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument("NEVPT2::calc_energy: a closed-shell RHF reference is required");
    drive_converged(mf, frame, nullptr, "NEVPT2::calc_energy");
    const auto* cache = mf.post_hf_coulomb_cache_();
    xt::xtensor<double, 3> packed;
    if (!cache || !cache->expand_unscreened_coulomb(packed, mf.integral_view_().spherical()))
        mf.materialize_eri_();
    typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(), mf.energy(), ncas_, nelecas_,
                             CasscfCycle::Nevpt2Reference{packed.storage(), mf.tol()}, weights_);
    auto& cycle = *loop_->cycle;
    if (cycle.n_mo > 64)
        throw std::invalid_argument("NEVPT2: determinant strings support at most 64 spatial orbitals");
    const auto cas = iterate(frame, Write::None, max_iter(), nullptr, {});
    ATV_INFO("[nevpt2] macro={} gradient={:.3e}", cas.iterations, cycle.residual());
    return contract(cycle);
}

template <typename Method>
struct CCSD<Method>::Loop
{
    using Cycle = std::conditional_t<std::is_same_v<Method, UHF>, internal::UccsdCycle, CcsdSpatialCycle>;
    using AmpStage = ATV::cpu::scf::AmpStage<Cycle>;
    /// Opens one amplitude cycle and drops it on every exit, including a throw.
    struct Hold
    {
        Loop* loop = nullptr;

        Hold(const CCSD& method, const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha,
             const RealMatrix* fit = nullptr)
            : loop(method.loop_.get())
        {
            if constexpr (!std::is_same_v<Method, UHF>)
            {
                loop->cycle = std::make_unique<Cycle>(ints, det, e_scf_ha, method.diis_history(), false, method.frozen_,
                                                      method.pno_threshold_);
            }
            else
            {
                loop->cycle = std::make_unique<Cycle>(ints, det, e_scf_ha, method.diis_history(), fit);
            }
        }

        ~Hold()
        {
            if (loop)
            {
                if constexpr (std::is_same_v<Method, RHF>)
                    loop->criterion.set_energy_check(false);
                loop->cycle.reset();
            }
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    std::unique_ptr<Cycle> cycle;
    AmpStage update;
    AmpStage mix;
    AmpStage energy;
    AmpStage check;
    AmplitudeConverged<Cycle> criterion;

    CCSDDensityResult density(Frame& frame, const CCSD& method, const xt::xtensor<double, 2>& coefficients,
                              const internal::TriplesResponse* response)
        requires std::is_same_v<Method, RHF>
    {
        cycle->diis.reset();
        internal::CcsdLambda left(*cycle, response);
        double norm = 0;
        if (!cycle->trivial)
        {
            LambdaUpdate stage(left, *cycle, method.diis_history());
            AmplitudeConverged test(method, "ccsd_lambda", cycle);
            norm = LambdaIteration{}.solve(frame, stage, test, method.max_iter());
        }
        auto result = left.density(coefficients, method.frozen_);
        result.lambda_residual = norm;
        return result;
    }

    explicit Loop(const internal::AmplitudeIteration& controls)
        : update(&cycle, controls, AmpStage::Kind::Update, "ccsd", "cpu::scf::CCSD"),
          mix(&cycle, controls, AmpStage::Kind::Mix, "ccsd", "cpu::scf::CCSD"),
          energy(&cycle, controls, AmpStage::Kind::Energy, "ccsd", "cpu::scf::CCSD"),
          check(&cycle, controls, AmpStage::Kind::Check, "ccsd", "cpu::scf::CCSD"),
          criterion(controls, "ccsd_amplitude", cycle)
    {
    }
};

template <typename Method>
CCSD<Method>::CCSD(Method& mf) : AmplitudeIteration("CCSD"), mf_(&mf), loop_(std::make_unique<Loop>(*this))
{
    this->on(ATV::cc::Phase::update).add_ref(loop_->update);
    this->on(ATV::cc::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::cc::Phase::energy).add_ref(loop_->energy);
    this->on(ATV::cc::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

template <typename Method>
// NOLINTNEXTLINE(bugprone-exception-escape): destroying a method while its loop dispatches has to end the program
CCSD<Method>::~CCSD()
{
    if (loop_)
        loop_->cycle.reset();
    this->shutdown();
}

template <typename Method>
CCSD<Method>::PriorEnergy CCSD<Method>::capture(const Frame& frame)
{
    PriorEnergy prior;
    if (frame.meta.contains(kEnergy.key))
    {
        prior.energy = true;
        prior.energy_v = frame.meta.get(kEnergy);
    }
    if (frame.meta.contains(kEnergyElectronic.key))
    {
        prior.electronic = true;
        prior.electronic_v = frame.meta.get(kEnergyElectronic);
    }
    return prior;
}

template <typename Method>
void CCSD<Method>::store_energy(Frame& frame, double e_ev, Write write, const PriorEnergy& prior)
{
    if (!frame.meta.contains(kEnergy.key))
        throw std::runtime_error("CCSD: reference SCF did not publish kEnergy");
    if (write == Write::Accumulate)
    {
        frame.meta.get(kEnergy) = (prior.energy ? prior.energy_v : 0.0) + e_ev;
    }
    else
    {
        frame.meta.get(kEnergy) = e_ev;
    }
    if (!frame.meta.contains(kEnergyElectronic.key))
        return;
    if (write == Write::Accumulate)
    {
        frame.meta.get(kEnergyElectronic) = (prior.electronic ? prior.electronic_v : 0.0) + e_ev;
    }
    else
    {
        frame.meta.get(kEnergyElectronic) = e_ev;
    }
}

template <typename Method>
CCSDResult CCSD<Method>::finish(Frame& frame, int executed, int cap, Write write, const PriorEnergy& prior)
{
    if (!this->converged())
    {
        throw std::invalid_argument("CCSD: amplitudes did not converge in " + std::to_string(cap) +
                                    " iterations (tol=" + std::to_string(tol()) + ").");
    }
    auto& cycle = *loop_->cycle;
    if constexpr (std::is_same_v<Method, UHF>)
    {
        l2_ = cycle.residual();
        maximum_ = cycle.maximum;
    }
    else if (cycle.has_domains())
    {
        pno_ranks_ = cycle.pno_ranks();
        pno_first_ = cycle.first_residual();
        pno_final_ = cycle.projected_residual();
    }
    const double e_corr = cycle.e_corr;
    const double e_scf = cycle.e_scf;
    const int reported = cycle.trivial ? 0 : executed;
    executed_ = executed;
    last_ = CCSDResult{e_corr, e_scf + e_corr, reported, true};
    if (write != Write::None)
    {
        store_energy(frame, last_.e_tot * units::kHartreeInEv, write, prior);
    }
    return last_;
}

template <typename Method>
CCSDResult CCSD<Method>::solve_amplitudes(Frame& frame, Write write, const PriorEnergy& prior, int cap,
                                          cpu::Context* nested)
{
    Method& mf = *mf_;
    const RealMatrix* fit = nullptr;
    if constexpr (std::is_same_v<Method, UHF>)
    {
        if (mf.density_fitting() == RI::JK)
            fit = &mf.post_hf_fitted_pairs_();
    }
    if (!fit)
        mf.materialize_eri_();
    typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy(), fit);
    if (nested)
    {
        const auto executed = static_cast<int>(cpu::Driver<ATV::cc::Phase>::run_nested(*nested, frame, cap));
        return finish(frame, executed, cap, write, prior);
    }
    return walk_amplitudes(frame, write, prior, cap);
}

template <typename Method>
CCSDResult CCSD<Method>::walk_amplitudes(Frame& frame, Write write, const PriorEnergy& prior, int cap, double* packed)
{
    this->setup_pass(frame);
    double previous = 0;
    if constexpr (std::is_same_v<Method, RHF>)
        loop_->criterion.set_energy_check(packed != nullptr);
    try
    {
        int executed = 0;
        for (int it = 0; it < cap; ++it)
        {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if constexpr (std::is_same_v<Method, RHF>)
            {
                if (packed)
                {
                    auto& cycle = *loop_->cycle;
                    auto& metrics = this->metrics();
                    metrics.energy_change = std::abs(cycle.e_corr - previous) * units::kHartreeInEv;
                    previous = cycle.e_corr;
                    if (cycle.residual() < tol() && !cycle.trivial)
                    {
                        *packed = right_increment(cycle);
                        metrics.residual = *packed;
                    }
                }
            }
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        const CCSDResult result = finish(frame, executed, cap, write, prior);
        this->teardown_pass();
        return result;
    }
    catch (...)
    {
        this->teardown_pass();
        throw;
    }
}

template <typename Method>
CCSDDensityResult CCSD<Method>::calc_density(Frame& frame)
    requires std::is_same_v<Method, RHF>
{
    if (pno_threshold_)
        throw std::invalid_argument("PNO-CCSD supports ground-state energies only");
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_density(native); });
    auto& mf = *mf_;
    if (mf.periodic() || mf.density_fitting() != RI::None || mf.coulomb() != Coulomb::Direct || !mf.ecp().empty() ||
        mf.x2c() || mf.level_shift() != 0 || mf.mom() != MomStyle::Off || mf.is_cpmd() || mf.is_xl_bomd() ||
        mf.solvent_eps_ > 0)
        throw std::invalid_argument("CCSD density requires canonical molecular all-electron RHF with exact integrals");
    const auto prior = capture(frame);
    drive_converged(mf, static_cast<const Frame&>(frame), nullptr, "CCSD::calc_density");
    mf.materialize_eri_();
    typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy());
    double t_norm = 0;
    walk_amplitudes(frame, Write::None, prior, max_iter(), &t_norm);
    auto result = loop_->density(frame, *this, mf.determinant().coefficients(SlaterDeterminant::Spin::alpha), nullptr);
    result.t_residual = t_norm;
    store_energy(frame, result.e_tot * units::kHartreeInEv, Write::Overwrite, prior);
    return result;
}

template <typename Method>
void CCSD<Method>::prepare_reference()
{
    clear_pno();
    const auto& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::calc_energy");
    if (mf.spin_ != SpinType::Restricted && !std::is_same_v<Method, UHF>)
        throw std::invalid_argument("CCSD::calc_energy: requires RHF or UHF");
    if constexpr (std::is_same_v<Method, UHF>)
    {
        if (mf.density_fitting() == RI::J || (mf.density_fitting() == RI::None && mf.coulomb() == Coulomb::RI))
            throw std::invalid_argument("UCCSD requires exact integrals or JK fitting on the UHF reference");
        if (mf.density_fitting() == RI::JK &&
            (mf.coulomb() == Coulomb::CFMM || mf.exact_exchange().value_or(1.) != 1. || mf.dispersion() ||
             !mf.ecp().empty() || mf.x2c() || !mf.point_charges().empty() || mf.solvent_eps_ > 0 ||
             mf.mom() != MomStyle::Off || mf.is_cpmd() || mf.is_xl_bomd()))
            throw std::invalid_argument("DF-UCCSD requires molecular all-electron ground-state UHF");
    }
    if constexpr (std::is_same_v<Method, RHF>)
    {
        if (pno_threshold_ && (mf.periodic() || mf.density_fitting() != RI::None || mf.coulomb() != Coulomb::Direct ||
                               !mf.ecp().empty() || !mf.point_charges().empty() || mf.solvent_eps_ > 0 ||
                               mf.mom() != MomStyle::Off || mf.is_cpmd() || mf.is_xl_bomd()))
        {
            throw std::invalid_argument(
                "PNO-CCSD requires molecular all-electron ground-state RHF with exact integrals");
        }
    }
}

template <typename Method>
CCSDResult CCSD<Method>::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    Method& mf = *mf_;
    prepare_reference();
    const PriorEnergy prior = capture(frame);
    // Only the completed UCCSD solve may publish an energy.
    using ReferenceFrame = std::conditional_t<std::is_same_v<Method, UHF>, const Frame, Frame>;
    drive_converged(mf, static_cast<ReferenceFrame&>(frame), nullptr, "CCSD::calc_energy");
    return solve_amplitudes(frame, Write::Overwrite, prior, max_iter(), nullptr);
}

template <typename Method>
CCSDResult CCSD<Method>::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    return calc_energy(scratch);
}

template <typename Method>
xt::xtensor<double, 2> CCSD<Method>::differentiate_(const Frame& frame) const
    requires std::is_same_v<Method, RHF>
{
    const RHF& reference = *mf_;
    return central_energy_gradient(frame, [&](Frame& displaced) {
        // A fresh solver per geometry leaves the reference state alone.
        RHF rhf{reference.basis(), reference.charge()};
        rhf.copy_settings_(reference);
        const auto residual = reference.residual_;
        rhf.set_convergence(std::min(reference.tol(), 1e-12), residual, reference.density_tol());
        rhf.set_max_iter(std::max(reference.max_iter(), 200));
        rhf.set_compute_force(false);
        CCSD<RHF> ccsd{rhf};
        ccsd.set_convergence(std::min(tol(), 1e-10));
        ccsd.set_max_iter(std::max(max_iter(), 100));
        ccsd.set_diis(diis_history());
        return ccsd.calc_energy(displaced).e_tot;
    });
}

template <typename Method>
GradientResult CCSD<Method>::triples_gradient_(Frame& frame, const PriorEnergy& prior)
    requires std::is_same_v<Method, RHF>
{
    auto& mf = *mf_;
    if (mf.periodic() || mf.coulomb() != Coulomb::Direct || !mf.ecp().empty() || mf.x2c() || mf.level_shift() != 0 ||
        mf.dispersion() || mf.external_field() != std::array<double, 3>{} || !mf.ghost_atoms().empty() ||
        mf.exact_exchange().value_or(1.) != 1.)
    {
        throw std::invalid_argument(
            "CCSD(T) forces require canonical isolated all-electron molecular RHF with exact integrals");
    }
    drive_converged(mf, static_cast<const Frame&>(frame), nullptr, "CCSD(T) forces");
    if (mf.integral_view_().spherical())
        throw std::invalid_argument("CCSD(T) forces require Cartesian basis functions");
    const auto& det = mf.determinant();
    using Spin = SlaterDeterminant::Spin;
    const auto& occ = det.occupations(Spin::alpha);
    for (std::size_t i = 0; i < occ.size(); ++i)
    {
        if (occ(i) != (i < static_cast<std::size_t>(det.n_electrons(Spin::alpha)) ? 1. : 0.))
            throw std::invalid_argument("CCSD(T) forces require integer Aufbau occupations");
    }
    mf.materialize_eri_();
    typename Loop::Hold hold(*this, mf.integral_view_(), det, mf.energy());
    double norm = 0;
    const auto cc = walk_amplitudes(frame, Write::None, prior, max_iter(), &norm);
    if (loop_->cycle->trivial)
    {
        mf.compute_gradient_(frame, true);
        return mf.last_grad_;
    }
    internal::TriplesResponse response;
    const double correction = loop_->cycle->triples(&response);
    const auto n = occ.size();
    auto density = loop_->density(frame, *this, xt::eye<double>(n), &response);
    return internal::ccsd_t_gradient(frame, mf.integral_view_(), det, std::move(density), response,
                                     cc.e_tot + correction);
}

template <typename Method>
GradientResult CCSD<Method>::compute_forces(Frame& frame, Write write, cpu::Context* nested, bool triples)
{
    if (pno_threshold_)
        throw std::invalid_argument("PNO-CCSD supports ground-state energies only");
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::calc_forces");
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("CCSD::calc_forces: closed-shell RHF reference only — UCCSD "
                                    "gradients "
                                    "are not implemented (no fallback). Use RHF.");
    }
    if (mf.density_fitting() != RI::None)
    {
        throw std::invalid_argument("CCSD::calc_forces: RI-CCSD gradients are not implemented — set "
                                    "ri=RI::None");
    }
    if (frozen_ != 0)
    {
        throw std::invalid_argument("CCSD::calc_forces: frozen-core CCSD "
                                    "gradients are not implemented — "
                                    "set frozen=0");
    }
    if (!mf.point_charges().empty())
        throw std::invalid_argument("CCSD::calc_forces: the forces on point charges are not implemented");
    if (mf.solvent_eps_ > 0 || mf.mom() != MomStyle::Off || mf.is_cpmd() || mf.is_xl_bomd())
    {
        throw std::invalid_argument("CCSD::calc_forces: supports neither a continuum solvent, a MOM reference nor an "
                                    "orbital propagator");
    }
    const PriorEnergy prior = capture(frame);
    GradientResult gr;
    if constexpr (std::is_same_v<Method, RHF>)
    {
        if (triples)
        {
            gr = triples_gradient_(frame, prior);
        }
        else
        {
            drive_converged(mf, frame, nullptr, "CCSD::calc_forces");
            mf.materialize_eri_();
            const CCSDResult ccsd = solve_amplitudes(frame, Write::None, prior, max_iter(), nested);
            gr = GradientResult{FromHartreeBohr{}, differentiate_(frame), ccsd.e_tot};
        }
    }
    else
    {
        throw std::invalid_argument("CCSD::calc_forces: use RHF");
    }
    mf.last_grad_ = gr;
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    const int natm = frame.nlocal();
    for (int A = 0; A < natm; ++A)
    {
        if (write == Write::Accumulate)
        {
            fx[A] += gr.forces(A, 0);
            fy[A] += gr.forces(A, 1);
            fz[A] += gr.forces(A, 2);
        }
        else
        {
            fx[A] = gr.forces(A, 0);
            fy[A] = gr.forces(A, 1);
            fz[A] = gr.forces(A, 2);
        }
    }
    store_energy(frame, gr.energy, write, prior);
    return gr;
}

template <typename Method>
GradientResult CCSD<Method>::calc_forces(Frame& frame, bool triples)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_forces(native, triples); });
    return compute_forces(frame, Write::Overwrite, nullptr, triples);
}

template <typename Method>
BigInt CCSD<Method>::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    }
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::CCSD: nested run has no Runtime");
    if (ctx.exec.forces_requested)
    {
        compute_forces(frame, Write::Accumulate, &ctx);
        return executed_;
    }
    Method& mf = *mf_;
    prepare_reference();
    const PriorEnergy prior = capture(frame);
    // Only the completed UCCSD solve may publish an energy.
    using ReferenceFrame = std::conditional_t<std::is_same_v<Method, UHF>, const Frame, Frame>;
    drive_converged(mf, static_cast<ReferenceFrame&>(frame), nullptr, "CCSD::calc_energy");
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter();
    solve_amplitudes(frame, Write::Accumulate, prior, cap, &ctx);
    return executed_;
}

template <typename Method>
EOMEECCSDResult CCSD<Method>::eom_ee_ccsd(Frame& frame, int n_states)
{
    if constexpr (!std::is_same_v<Method, RHF>)
    {
        throw std::invalid_argument("CCSD::eom_ee_ccsd requires closed-shell RHF");
    }
    else
    {
        auto& mf = *mf_;
        refuse_ks(mf.method_, "CCSD::eom_ee_ccsd");
        require_eom_reference(*this, mf, "EOM-EE");
        if (n_states < 1)
            throw std::invalid_argument("EOM-EE requires a positive root count");
        if (units::needs_conversion(frame, "electronic"))
        {
            return units::evaluate_in(frame, "electronic",
                                      [&](Frame& native) { return eom_ee_ccsd(native, n_states); });
        }
        const auto prior = capture(frame);
        drive_converged(mf, frame, nullptr, "CCSD::eom_ee_ccsd");
        const auto& det = mf.determinant();
        const auto& eps = det.orbital_energies(SlaterDeterminant::Spin::alpha);
        const int occupied = det.n_electrons(SlaterDeterminant::Spin::alpha);
        if (n_states > internal::EomEeSinglet::dimension(occupied, static_cast<int>(eps.size()) - occupied))
            throw std::invalid_argument("Too many EOM-EE singlet states");
        mf.materialize_eri_();
        typename Loop::Hold hold(*this, mf.integral_view_(), det, mf.energy());
        const auto& cycle = *loop_->cycle;
        const auto ground = walk_amplitudes(frame, Write::None, prior, max_iter());
        auto result = internal::EomEeSinglet(cycle.eri, cycle.t1, cycle.t2, eps).solve(n_states);
        result.e_corr_ha = ground.e_corr;
        result.e_ccsd_ha = ground.e_tot;
        result.ccsd_iterations = ground.iterations;
        store_energy(frame, ground.e_tot * units::kHartreeInEv, Write::Overwrite, prior);
        return result;
    }
}

template <typename Method>
EOMIPCCSDResult CCSD<Method>::cvs_eom_ip_ccsd(Frame& frame, int n_core, int n_states)
    requires std::is_same_v<Method, RHF>
{
    return charged<EOMIPCCSDResult>(frame, n_states, n_core);
}

template <typename Method>
EOMIPCCSDResult CCSD<Method>::eom_ip_ccsd(Frame& frame, int n_states)
{
    return charged<EOMIPCCSDResult>(frame, n_states, std::nullopt);
}

template <typename Method>
EOMEACCSDResult CCSD<Method>::eom_ea_ccsd(Frame& frame, int n_states)
{
    return charged<EOMEACCSDResult>(frame, n_states, std::nullopt);
}

template <typename Method>
template <class Result>
Result CCSD<Method>::charged(Frame& frame, int n_states, std::optional<int> core)
{
    constexpr bool unrestricted = std::is_same_v<Method, UHF>;
    if constexpr (!std::is_same_v<Method, RHF> && !unrestricted)
    {
        throw std::invalid_argument("Charged EOM requires a closed-shell RHF reference");
    }
    else
    {
        auto& mf = *mf_;
        require_eom_reference(*this, mf, "Charged EOM");
        if (core.value_or(1) < 1 || n_states < 1)
            throw std::invalid_argument("Charged EOM requires positive counts");
        if (units::needs_conversion(frame, "electronic"))
        {
            return units::evaluate_in(frame, "electronic",
                                      [&](Frame& native) { return charged<Result>(native, n_states, core); });
        }
        const auto prior = capture(frame);
        using ReferenceFrame = std::conditional_t<unrestricted, const Frame, Frame>;
        drive_converged(mf, static_cast<ReferenceFrame&>(frame), nullptr, "CCSD charged EOM");
        if (mf.integral_view_().has_ecp)
            throw std::invalid_argument("Charged EOM requires all-electron orbitals");
        mf.materialize_eri_();
        typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy());
        const auto& cycle = *loop_->cycle;
        constexpr bool ip = std::is_same_v<Result, EOMIPCCSDResult>;
        int active = 0;
        if constexpr (unrestricted)
        {
            using Operator = std::conditional_t<ip, internal::UeomIp, internal::UeomEa>;
            Operator::check_count(cycle.solution, n_states);
        }
        else
        {
            const int pairs = ip ? cycle.no : cycle.nv;
            active = core.value_or(pairs);
            const ATV::scf::internal::IpAdcSpace space(pairs, ip ? cycle.nv : cycle.no, active);
            if (n_states > space.dimension())
                throw std::invalid_argument("Too many charged EOM states");
        }
        const auto ground = walk_amplitudes(frame, Write::None, prior, max_iter());
        Result result;
        if constexpr (unrestricted)
        {
            if constexpr (ip)
            {
                result = internal::UeomIp::solve(cycle.solution, n_states);
            }
            else
            {
                result = internal::UeomEa(cycle).solve(n_states);
            }
        }
        else
        {
            const auto& eps = mf.determinant().orbital_energies(SlaterDeterminant::Spin::alpha);
            if constexpr (ip)
            {
                result = internal::CvsEomIp(cycle.eri, cycle.t1, cycle.t2, eps, active).solve(n_states);
            }
            else
            {
                result = internal::EomEa(cycle.eri, cycle.t1, cycle.t2, eps).solve(n_states);
            }
        }
        result.e_corr_ha = cycle.e_corr;
        result.e_ccsd_ha = ground.e_tot;
        result.ccsd_iterations = ground.iterations;
        store_energy(frame, ground.e_tot * units::kHartreeInEv, Write::Overwrite, prior);
        return result;
    }
}

template <typename Method>
EOMSFCCSDResult CCSD<Method>::eom_sf_ccsd(Frame& frame, int n_states, const SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](Frame& native) { return eom_sf_ccsd(native, n_states, guess); });
    }
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::eom_sf_ccsd");
    if constexpr (!std::is_same_v<Method, UHF>)
    {
        throw std::invalid_argument("CCSD::eom_sf_ccsd: unrestricted UHF reference required. "
                                    "Closed-shell EE is CCSD::eom_ee_ccsd.");
    }
    else
    {
        if (mf.density_fitting() != RI::None || mf.coulomb() == Coulomb::RI)
            throw std::invalid_argument("EOM-SF-CCSD requires exact integrals");
        drive_converged(mf, frame, guess, "CCSD::eom_sf_ccsd");
        mf.materialize_eri_();
        typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy());
        auto& solution = loop_->cycle->solution;
        solution.result = walk_amplitudes(frame, Write::None, {}, max_iter());
        return eom_sf_ccsd_energies(solution, n_states);
    }
}

template <typename Method>
CCSDTResult CCSD<Method>::ccsd_t(Frame& frame)
{
    if (pno_threshold_)
        throw std::invalid_argument("PNO-CCSD supports ground-state energies only");
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return ccsd_t(native); });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::ccsd_t");
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("CCSD::ccsd_t: closed-shell RHF reference only — UHF / ROHF / GHF "
                                    "CCSD(T) is not implemented (no fallback). Use RHF.");
    }
    drive_converged(mf, frame, nullptr, "CCSD::ccsd_t");
    mf.materialize_eri_();
    if constexpr (!std::is_same_v<Method, UHF>)
    {
        typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy());
        const auto cc = walk_amplitudes(frame, Write::None, {}, max_iter());
        const double t = loop_->cycle->triples();
        store_energy(frame, (cc.e_tot + t) * units::kHartreeInEv, Write::Overwrite, {});
        return {cc.e_corr + t, cc.e_tot + t, cc.e_corr, t, cc.iterations, cc.converged};
    }
    else
    {
        throw std::invalid_argument("CCSD(T) requires RHF");
    }
}

template <typename Method>
struct CC2<Method>::Loop
{
    using AmpStage = ATV::cpu::scf::AmpStage<CcsdSpatialCycle>;
    struct Hold
    {
        Loop* loop = nullptr;

        Hold(const CC2& method, const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha)
            : loop(method.loop_.get())
        {
            loop->cycle =
                std::make_unique<CcsdSpatialCycle>(ints, det, e_scf_ha, method.diis_history(), /*cc2_on=*/true);
        }

        ~Hold()
        {
            if (loop)
                loop->cycle.reset();
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    std::unique_ptr<CcsdSpatialCycle> cycle;
    AmpStage update;
    AmpStage mix;
    AmpStage energy;
    AmpStage check;
    AmplitudeConverged<CcsdSpatialCycle> criterion;

    explicit Loop(const internal::AmplitudeIteration& controls)
        : update(&cycle, controls, AmpStage::Kind::Update, "cc2", "cpu::scf::CC2"),
          mix(&cycle, controls, AmpStage::Kind::Mix, "cc2", "cpu::scf::CC2"),
          energy(&cycle, controls, AmpStage::Kind::Energy, "cc2", "cpu::scf::CC2"),
          check(&cycle, controls, AmpStage::Kind::Check, "cc2", "cpu::scf::CC2"),
          criterion(controls, "cc2_amplitude", cycle)
    {
    }
};

template <typename Method>
CC2<Method>::CC2(Method& mf) : AmplitudeIteration("CC2"), mf_(&mf), loop_(std::make_unique<Loop>(*this))
{
    this->on(ATV::cc::Phase::update).add_ref(loop_->update);
    this->on(ATV::cc::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::cc::Phase::energy).add_ref(loop_->energy);
    this->on(ATV::cc::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

template <typename Method>
// NOLINTNEXTLINE(bugprone-exception-escape): destroying a method while its loop dispatches has to end the program
CC2<Method>::~CC2()
{
    if (loop_)
        loop_->cycle.reset();
    this->shutdown();
}

template <typename Method>
CC2<Method>::PriorEnergy CC2<Method>::capture(const Frame& frame)
{
    PriorEnergy prior;
    if (frame.meta.contains(kEnergy.key))
    {
        prior.energy = true;
        prior.energy_v = frame.meta.get(kEnergy);
    }
    if (frame.meta.contains(kEnergyElectronic.key))
    {
        prior.electronic = true;
        prior.electronic_v = frame.meta.get(kEnergyElectronic);
    }
    return prior;
}

template <typename Method>
void CC2<Method>::store_energy(Frame& frame, double e_ev, Write write, const PriorEnergy& prior)
{
    if (!frame.meta.contains(kEnergy.key))
        throw std::runtime_error("CC2: reference SCF did not publish kEnergy");
    if (write == Write::Accumulate)
    {
        frame.meta.get(kEnergy) = (prior.energy ? prior.energy_v : 0.0) + e_ev;
    }
    else
    {
        frame.meta.get(kEnergy) = e_ev;
    }
    if (!frame.meta.contains(kEnergyElectronic.key))
        return;
    if (write == Write::Accumulate)
    {
        frame.meta.get(kEnergyElectronic) = (prior.electronic ? prior.electronic_v : 0.0) + e_ev;
    }
    else
    {
        frame.meta.get(kEnergyElectronic) = e_ev;
    }
}

template <typename Method>
CC2Result CC2<Method>::finish(Frame& frame, int executed, int cap, Write write, const PriorEnergy& prior)
{
    if (!this->converged())
    {
        throw std::invalid_argument("CC2: amplitudes did not converge in " + std::to_string(cap) +
                                    " iterations (tol=" + std::to_string(tol()) + ").");
    }
    const CcsdSpatialCycle& cycle = *loop_->cycle;
    const double e_corr = cycle.e_corr;
    const double e_scf = cycle.e_scf;
    const int reported = cycle.trivial ? 0 : executed;
    executed_ = executed;
    last_ = CC2Result{e_corr, e_scf + e_corr, reported, true};
    if (write != Write::None)
        store_energy(frame, last_.e_tot * units::kHartreeInEv, write, prior);
    return last_;
}

template <typename Method>
void CC2<Method>::require_reference(const char* what) const
{
    const Method& mf = *mf_;
    refuse_ks(mf.method_, what);
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument(std::string(what) + ": closed-shell RHF reference only — UHF / ROHF / GHF CC2 "
                                                        "is not implemented (no fallback). Use RHF.");
    }
}

template <typename Method>
CC2Result CC2<Method>::solve(Frame& frame, Write write, int cap, cpu::Context* nested)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (nested && nested->exec.runtime)
                binding.emplace(*nested->exec.runtime, native);
            return solve(native, write, cap, nested);
        });
    }
    require_reference("CC2::calc_energy");
    const PriorEnergy prior = capture(frame);
    Method& mf = *mf_;
    drive_converged(mf, frame, nullptr, "CC2::calc_energy");
    mf.materialize_eri_();
    typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy());
    if (nested)
    {
        const auto executed = static_cast<int>(cpu::Driver<ATV::cc::Phase>::run_nested(*nested, frame, cap));
        return finish(frame, executed, cap, write, prior);
    }
    return walk_amplitudes(frame, write, prior, cap);
}

template <typename Method>
CC2Result CC2<Method>::walk_amplitudes(Frame& frame, Write write, const PriorEnergy& prior, int cap)
{
    this->setup_pass(frame);
    try
    {
        int executed = 0;
        for (int it = 0; it < cap; ++it)
        {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        const CC2Result result = finish(frame, executed, cap, write, prior);
        this->teardown_pass();
        return result;
    }
    catch (...)
    {
        this->teardown_pass();
        throw;
    }
}

template <typename Method>
CC2Result CC2<Method>::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    return solve(frame, Write::Overwrite, max_iter(), nullptr);
}

template <typename Method>
CC2Result CC2<Method>::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    return calc_energy(scratch);
}

template <typename Method>
BigInt CC2<Method>::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::CC2: nested run has no Runtime");
    if (ctx.exec.forces_requested)
    {
        throw std::invalid_argument("CC2: nuclear forces are not implemented — this method "
                                    "provides energy only");
    }
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter();
    solve(frame, Write::Accumulate, cap, &ctx);
    return executed_;
}

template <typename Method>
EOMCC2Result CC2<Method>::eom_cc2(Frame& frame, int n_states)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return eom_cc2(native, n_states); });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CC2::eom_cc2");
    if (mf.spin_ != SpinType::Restricted)
    {
        throw std::invalid_argument("CC2::eom_cc2: closed-shell RHF reference only — EOM-CC2 is the "
                                    "cc2=True EOM-EE singlet, not a UHF / ROHF / GHF entry (no "
                                    "fallback). Use RHF.");
    }
    drive_converged(mf, frame, nullptr, "CC2::eom_cc2");
    mf.materialize_eri_();
    typename Loop::Hold hold(*this, mf.integral_view_(), mf.determinant(), mf.energy());
    const CC2Result ground = walk_amplitudes(frame, Write::None, {}, max_iter());
    return eom_cc2_energies(spin_orbital_solution(*loop_->cycle,
                                                  mf.determinant().orbital_energies(SlaterDeterminant::Spin::alpha),
                                                  {ground.e_corr, ground.e_tot, ground.iterations, ground.converged}),
                            n_states);
}

#define ATV_INST_POSTHF(T)                                                                                             \
    template class MP2<T>;                                                                                             \
    template class MP3<T>;                                                                                             \
    template class MP4<T>;                                                                                             \
    template class FCI<T>;                                                                                             \
    template class CASCI<T>;                                                                                           \
    template class CASSCF<T>;                                                                                          \
    template class QDNEVPT2<T>;                                                                                        \
    template class NEVPT2<T>;                                                                                          \
    template class CCSD<T>;                                                                                            \
    template class CC2<T>;

ATV_INST_POSTHF(RHF)
ATV_INST_POSTHF(ROHF)
ATV_INST_POSTHF(UHF)
ATV_INST_POSTHF(GHF)
ATV_INST_POSTHF(RKS)
ATV_INST_POSTHF(UKS)
ATV_INST_POSTHF(ROKS)

#undef ATV_INST_POSTHF

} // namespace ATV::cpu::scf
