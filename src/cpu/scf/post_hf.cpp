#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/post_hf.cpp
/// @brief Post-HF entry points. Algorithms stay in the internal packs
///        (mp2.kernel, CCSD.kernel / ccsd_t, CASCI/CASSCF, NEVPT). This file
///        only moves the dispatch off MeanFieldMethod.

#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "atomiverse/cpu/scf/post_hf.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/scf/internal/casci_pack.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include "atomiverse/cpu/scf/internal/casscf_gradient.h"
#include "atomiverse/cpu/scf/internal/ccsd_gradient.h"
#include "atomiverse/cpu/scf/internal/ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"
#include "atomiverse/cpu/scf/internal/cvs_eom_ip.h"
#include "atomiverse/cpu/scf/internal/dispersion.h"
#include "atomiverse/cpu/scf/internal/eom_cc2_pack.h"
#include "atomiverse/cpu/scf/internal/eom_ea_ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/eom_ee_ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/eom_sf_ccsd_pack.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/fci_pack.h"
#include "atomiverse/cpu/scf/internal/mp2_gradient.h"
#include "atomiverse/cpu/scf/internal/mp2_pack.h"
#include "atomiverse/cpu/scf/internal/mp3_pack.h"
#include "atomiverse/cpu/scf/internal/mp4_pack.h"
#include "atomiverse/cpu/scf/internal/nevpt2_pack.h"
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include "atomiverse/cpu/scf/methods.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace {

void refuse_ks(MeanFieldType method, const char* entry) {
    if (method == MeanFieldType::KS)
        throw std::invalid_argument(
            std::string(entry)
            + ": a Kohn–Sham reference is refused. CC, CI, CAS, and MP3/MP4 "
              "take a Hartree–Fock mean field. The explicit KS product is "
              "MP2 on RKS (double hybrid), not this entry.");
}

void write_gradient(Frame& frame, const GradientResult& gr) {
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    const int natm = static_cast<int>(frame.nlocal());
    for (int A = 0; A < natm; ++A) {
        fx[A] = gr.forces(A, 0);
        fy[A] = gr.forces(A, 1);
        fz[A] = gr.forces(A, 2);
    }
    frame.meta.get(kEnergy) = gr.energy;
}

template <typename Method, typename Input>
void drive_converged(Method& mf, Input& frame, const SCFInitialGuess* guess,
                     const char* entry) {
    mf.calc_energy(frame, guess);
    if (!mf.converged())
        throw std::invalid_argument(
            std::string(entry)
            + ": SCF reference did not converge — refusing to compute a "
              "correlation correction on a non-stationary determinant "
              "(no fallback)");
}

/// One plan operation per CC amplitude phase.
template <class Cycle>
class AmpStage : public cpu::Component {
  public:
    enum class Kind { Update, Mix, Energy, Check };

    AmpStage(std::unique_ptr<Cycle>* cycle, Kind kind, const char* prefix,
             const char* who, double tol = 0)
        : cycle_(cycle), kind_(kind), prefix_(prefix), who_(who), tol_(tol) {}

    std::string name() const override {
        const char* tail = "update";
        switch (kind_) {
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

    void launch(const cpu::LaunchContext& ctx) override {
        // Bound to one phase, so the runtime only calls this on that phase.
        if (!cycle_ || !*cycle_)
            throw std::runtime_error(std::string(who_)
                                     + ": amplitude cycle is not open");
        Cycle& cycle = **cycle_;
        if (kind_ == Kind::Update) {
            cycle.update();
            return;
        }
        if (kind_ == Kind::Mix) {
            cycle.mix();
            return;
        }
        if (kind_ == Kind::Energy) {
            cycle.energy();
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error(
                std::string(who_) + ": check stage has no ConvergenceMetrics");
        const double ha = cycle.e_scf + cycle.e_corr;
        ctx.runtime.loop.metrics->energy = ha * units::kHartreeInEv;
        ctx.runtime.loop.metrics->residual = cycle.residual();
        if constexpr (std::is_same_v<Cycle, internal::UccsdCycle>) {
            ctx.runtime.loop.metrics->energy_change =
                cycle.energy_change * units::kHartreeInEv;
            // A small incoming step need not imply a small residual after
            // Pulay extrapolation. Check both before the criterion votes.
            if (cycle.residual() < tol_) {
                const double incoming = cycle.residual();
                cycle.update();
                ctx.runtime.loop.metrics->residual =
                    std::max(incoming, cycle.residual());
            }
        }
    }

  private:
    std::unique_ptr<Cycle>* cycle_ = nullptr;
    Kind kind_ = Kind::Update;
    const char* prefix_ = "ccsd";
    const char* who_ = "cpu::scf::CCSD";
    double tol_;
};

/// @brief Judge the amplitude norm and, for UHF, the change in energy.
class AmplitudeConverged : public cpu::Criterion {
  public:
    AmplitudeConverged(double tol, const char* name, bool unrestricted = false)
        : tol_(tol), name_(name), unrestricted_(unrestricted) {}

    std::string name() const override { return name_; }

    bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext&) override {}

    ATV::Verdict verdict(const cpu::LoopState& state) override {
        if (state.metrics.residual < tol_
            && (!unrestricted_
                || state.metrics.energy_change < 1e-12 * units::kHartreeInEv))
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    double tol_ = 0.0;
    const char* name_ = "ccsd_amplitude";
    bool unrestricted_;
};

/// One plan op per CASSCF macro phase. Math is `CasscfCycle`.
class McStage : public cpu::Component {
  public:
    enum class Kind { Rotate, Casci, Gradient, Check };

    McStage(std::unique_ptr<CasscfCycle>* cycle, Kind kind)
        : cycle_(cycle), kind_(kind) {}

    std::string name() const override {
        switch (kind_) {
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

    void launch(const cpu::LaunchContext& ctx) override {
        if (!cycle_ || !*cycle_)
            throw std::runtime_error(
                "cpu::scf::CASSCF: orbital cycle is not open");
        CasscfCycle& cycle = **cycle_;
        if (kind_ == Kind::Rotate) {
            cycle.rotate();
            return;
        }
        if (kind_ == Kind::Casci) {
            cycle.casci();
            return;
        }
        if (kind_ == Kind::Gradient) {
            cycle.gradient();
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error(
                "cpu::scf::CASSCF: check stage has no ConvergenceMetrics");
        ctx.runtime.loop.metrics->energy = cycle.e_cas * units::kHartreeInEv;
        if (cycle.bfgs) {
            ctx.runtime.loop.metrics->residual = cycle.bfgs->gradient_norm;
            ctx.runtime.loop.metrics->energy_change =
                cycle.bfgs->energy_change * units::kHartreeInEv;
        } else {
            ctx.runtime.loop.metrics->residual = cycle.residual();
        }
    }

  private:
    std::unique_ptr<CasscfCycle>* cycle_ = nullptr;
    Kind kind_ = Kind::Rotate;
};

/// Single-state CASSCF uses max |g|. Ensembles and PT2 also need stable energy
/// and active density.
class OrbitalGradientConverged : public cpu::Criterion {
  public:
    OrbitalGradientConverged(double tol,
                             const std::unique_ptr<CasscfCycle>& cycle)
        : tol_(tol), cycle_(cycle) {}

    std::string name() const override { return "casscf_orbital"; }

    bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext&) override {}

    ATV::Verdict verdict(const cpu::LoopState& state) override {
        if (cycle_->rejected)
            return ATV::Verdict::Continue;
        if (!cycle_->weights.empty() && !cycle_->pairs.empty()
            && !(cycle_->energy_change < 1e-12
                 && cycle_->density_change < 3 * tol_))
            return ATV::Verdict::Continue;
        if (cycle_->bfgs && !cycle_->pairs.empty()) {
            const auto& bfgs = *cycle_->bfgs;
            if (!(bfgs.energy_change < bfgs.energy_tol
                  && bfgs.density_change < 3 * tol_))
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
MP2<Method>::MP2(Method& mf) : mf_(&mf) {}

template <typename Method>
MP2Result MP2<Method>::calc_energy(Frame& frame, const SCFInitialGuess* guess) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native, guess);
        });
    Method& mf = *mf_;
    if (mf.method_ == MeanFieldType::KS && mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            "MP2::calc_energy: Kohn–Sham MP2 is only the restricted "
            "double-hybrid path "
            "(RKS). UKS and ROKS are not that product — use RKS or an HF "
            "reference.");
    if (mf.spin_ == SpinType::Generalized)
        throw std::invalid_argument(
            "MP2::calc_energy: a GHF (spinor) reference is not supported — the "
            "MP2 "
            "pack has no spinor transformation. Use RHF or UHF.");
    drive_converged(mf, frame, guess, "MP2::calc_energy");
    const auto* cached_jk = mf.post_hf_coulomb_cache_();
    if (mf.ri == RI::None && !cached_jk)
        mf.materialize_eri_();
    if ((mf.spin_ == SpinType::Unrestricted
         || mf.spin_ == SpinType::RestrictedOpen)
        && frozen != 0) {
        throw std::invalid_argument(
            "MP2::calc_energy: frozen-core UMP2/ROMP2 is not supported — set "
            "frozen=0, or use closed-shell RHF.");
    }
    MP2Result result{};
    if (mf.ri != RI::None) {
        if (mf.spin_ != SpinType::Restricted)
            throw std::invalid_argument(
                "MP2::calc_energy: RI-MP2 is closed-shell only — set "
                "ri=RI::None for "
                "UMP2/ROMP2, or use RHF.");
        result = ri_mp2_energy(mf.integral_view_(), mf.determinant(),
                               mf.energy(), mf.post_hf_fitted_pairs_(), frozen,
                               os_scale, ss_scale);
    } else if (mf.spin_ == SpinType::RestrictedOpen) {
        result = romp2_energy(mf.integral_view_(), mf.determinant(),
                              mf.F_alpha_uncoupled_, mf.F_beta_uncoupled_,
                              mf.energy(), os_scale, ss_scale, cached_jk);
    } else if (mf.spin_ == SpinType::Unrestricted) {
        result = ump2_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                             os_scale, ss_scale, cached_jk);
    } else {
        result = mp2_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                            frozen, os_scale, ss_scale, cached_jk);
    }
    frame.meta.get(kEnergy) = result.e_tot * units::kHartreeInEv;
    return result;
}

template <typename Method>
GradientResult MP2<Method>::calc_forces(Frame& frame,
                                        const SCFInitialGuess* guess) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_forces(native, guess);
        });
    Method& mf = *mf_;
    if (mf.method_ == MeanFieldType::KS && mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            "MP2::calc_forces: Kohn–Sham MP2 is only the restricted "
            "double-hybrid "
            "path "
            "(RKS). UKS and ROKS are not that product — use RKS or an HF "
            "reference.");
    if (mf.spin_ != SpinType::Restricted && mf.spin_ != SpinType::Unrestricted)
        throw std::invalid_argument("MP2::calc_forces: RMP2 (RHF) or UMP2 "
                                    "(UHF) analytic gradient only — "
                                    "ROHF/ROMP2 gradients are a follow-up");
    if (mf.ri != RI::None)
        throw std::invalid_argument(
            "MP2::calc_forces: RI-MP2 gradients are not implemented — set "
            "ri=RI::None");
    if (frozen != 0)
        throw std::invalid_argument("MP2::calc_forces: frozen-core MP2 "
                                    "gradients are not implemented — set "
                                    "frozen=0");
    if (std::fabs(os_scale - 1.0) > 0.0 || std::fabs(ss_scale - 1.0) > 0.0)
        throw std::invalid_argument(
            "MP2::calc_forces: spin-component-scaled MP2 gradients are not "
            "implemented — keep os_scale=ss_scale=1");

    drive_converged(mf, frame, guess, "MP2::calc_forces");
    mf.materialize_eri_();

    GradientResult gr;
    if (mf.spin_ == SpinType::Unrestricted) {
        const MP2Result corr =
            ump2_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                        /*os_scale=*/1.0, /*ss_scale=*/1.0);
        gr = internal::ump2_analytic_forces(frame, mf.integral_view_(),
                                            mf.determinant(), mf.energy(),
                                            corr.e_corr);
    } else {
        const MP2Result corr =
            mp2_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                       /*n_frozen=*/0, /*os_scale=*/1.0, /*ss_scale=*/1.0);
        gr = internal::mp2_analytic_forces(frame, mf.integral_view_(),
                                           mf.determinant(), mf.energy(),
                                           corr.e_corr);
    }
    internal::add_dispersion_forces(frame, mf.d4, gr);
    mf.last_grad_ = gr;
    write_gradient(frame, gr);
    return gr;
}

template <typename Method>
MP3<Method>::MP3(Method& mf) : mf_(&mf) {}

template <typename Method>
MP3Result MP3<Method>::calc_energy(Frame& frame, const SCFInitialGuess* guess) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native, guess);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "MP3::calc_energy");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument("MP3::calc_energy: closed-shell RMP3 only "
                                    "— use RHF (open-shell MP3 is a "
                                    "follow-up).");
    if (mf.ri != RI::None)
        throw std::invalid_argument(
            "MP3::calc_energy: RI-MP3 is not implemented — set ri=RI::None");
    drive_converged(mf, frame, guess, "MP3::calc_energy");
    const auto* cached_jk = mf.post_hf_coulomb_cache_();
    if (!cached_jk)
        mf.materialize_eri_();
    const MP3Result result = mp3_energy(mf.integral_view_(), mf.determinant(),
                                        mf.energy(), frozen, cached_jk);
    frame.meta.get(kEnergy) = result.e_tot * units::kHartreeInEv;
    return result;
}

template <typename Method>
MP4<Method>::MP4(Method& mf) : mf_(&mf) {}

template <typename Method>
MP4Result MP4<Method>::calc_energy(Frame& frame, const SCFInitialGuess* guess) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native, guess);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "MP4::calc_energy");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument("MP4::calc_energy: closed-shell RMP4 only "
                                    "— use RHF (open-shell MP4 is a "
                                    "follow-up).");
    if (mf.ri != RI::None)
        throw std::invalid_argument(
            "MP4::calc_energy: RI-MP4 is not implemented — set ri=RI::None");
    drive_converged(mf, frame, guess, "MP4::calc_energy");
    mf.materialize_eri_();
    return mp4_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                      frozen);
}

void SelectedCIResult::publish(Frame& frame, double reference_energy) {
    e_corr = e_tot - reference_energy;
    converged = true;
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) =
        e_tot * units::kHartreeInEv;
}

SelectedCIResult SelectedCI::calc_energy(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native);
        });
    if (rhf_.periodic || rhf_.ri != RI::None)
        throw std::invalid_argument("SelectedCI requires molecular exact RHF");
    internal::validate_selected_ci(*this, internal::selected_ci_cpu_width);
    drive_converged(rhf_, frame, nullptr, "SelectedCI::calc_energy");
    using Spin = SlaterDeterminant::Spin;
    const auto& det = rhf_.determinant();
    const xt::xtensor<double, 2> c = det.coefficients(Spin::alpha);
    const int n = static_cast<int>(c.shape(1));
    if (n > internal::selected_ci_max_orbitals
        || det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
        throw std::invalid_argument(
            "SelectedCI requires closed shell and <= 56 MOs");
    rhf_.materialize_eri_();
    const auto ints = rhf_.integral_view_();
    const auto h = mo_hcore(ints.Hcore, c, n);
    const auto g = ao2mo_full(ints.ERI, c, n);
    internal::SelectedSpace space(*this, h, g, det.n_electrons(Spin::alpha));
    space.adapt(frame);
    SelectedCIResult result{};
    result.e_tot = space.energy + ints.V_nuc + rhf_.energy_disp();
    result.residual = space.norm;
    result.macrocycles = space.cycles;
    result.workspace_bytes = space.workspace_bytes();
    result.matvecs = space.matvecs;
    result.alpha_ = space.alphas();
    result.beta_ = space.betas();
    result.coefficients_ = std::move(space.coefficients);
    result.publish(frame, rhf_.energy());
    return result;
}

template <typename Method>
FCI<Method>::FCI(Method& mf) : mf_(&mf) {}

template <typename Method>
FCIResult FCI<Method>::calc_energy(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "FCI::calc_energy");
    if (mf.spin_ == SpinType::RestrictedOpen)
        throw std::invalid_argument(
            "FCI::calc_energy: an ROHF reference is not supported — the FCI "
            "pack "
            "requires a closed-shell reference. Use RHF.");
    if (mf.spin_ == SpinType::Generalized)
        throw std::invalid_argument(
            "FCI::calc_energy: a GHF (spinor) reference is not supported — the "
            "FCI "
            "pack requires a closed-shell reference. Use RHF.");
    drive_converged(mf, frame, nullptr, "FCI::calc_energy");
    mf.materialize_eri_();
    return fci_energy(mf.integral_view_(), mf.determinant(), mf.energy());
}

template <typename Method>
CASCI<Method>::CASCI(Method& mf) : mf_(&mf) {}

template <typename Method>
CASCIResult CASCI<Method>::calc_energy(Frame& frame, int ncas, int nelecas) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native, ncas, nelecas);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CASCI::calc_energy");
    if (mf.spin_ == SpinType::RestrictedOpen)
        throw std::invalid_argument("CASCI::calc_energy: an ROHF reference is "
                                    "not supported — closed-shell "
                                    "CASCI requires RHF.");
    if (mf.spin_ == SpinType::Generalized)
        throw std::invalid_argument(
            "CASCI::calc_energy: a GHF (spinor) reference is not supported — "
            "closed-shell CASCI requires RHF.");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument("CASCI::calc_energy: closed-shell RHF "
                                    "reference only — UHF CASCI is not "
                                    "implemented (no fallback). Use RHF.");
    drive_converged(mf, frame, nullptr, "CASCI::calc_energy");
    const auto* cached_jk = mf.post_hf_coulomb_cache_();
    if (!cached_jk)
        mf.materialize_eri_();
    return casci_energy(mf.integral_view_(), mf.determinant(), mf.energy(),
                        ncas, nelecas, cached_jk);
}

template <typename Method>
struct CASSCF<Method>::Loop {
    /// Opens one orbital cycle and drops it on every exit, including a throw.
    struct Hold {
        Loop* loop = nullptr;

        Hold(Loop& loop_in, const internal::IntegralView& ints,
             const SlaterDeterminant& det, double e_scf_ha, int ncas_in,
             int nelecas_in, CasscfCycle::Source source,
             std::span<const double> weights = {})
            : loop(&loop_in) {
            loop->cycle = std::make_unique<CasscfCycle>(
                ints, det, e_scf_ha, ncas_in, nelecas_in, source, weights);
        }

        ~Hold() {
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

    explicit Loop(double tol_in)
        : rotate(&cycle, McStage::Kind::Rotate),
          casci(&cycle, McStage::Kind::Casci),
          gradient(&cycle, McStage::Kind::Gradient),
          check(&cycle, McStage::Kind::Check), criterion(tol_in, cycle) {}
};

template <typename Method>
CASSCF<Method>::CASSCF(Method& mf, int ncas_in, int nelecas_in)
    : CASSCF(mf, ncas_in, nelecas_in, std::max(mf.tol, 1e-8), 50) {}

template <typename Method>
CASSCF<Method>::CASSCF(Method& mf, int ncas_in, int nelecas_in,
                       double orb_tol_in, int max_macro_in)
    : ncas(ncas_in), nelecas(nelecas_in), orb_tol(orb_tol_in),
      max_macro(max_macro_in), mf_(&mf),
      loop_(std::make_unique<Loop>(orb_tol_in)) {
    if (ncas <= 0)
        throw std::invalid_argument("CASSCF: ncas must be positive (got "
                                    + std::to_string(ncas) + ")");
    if (nelecas < 0 || (nelecas % 2) != 0)
        throw std::invalid_argument(
            "CASSCF: closed-shell CAS requires even nelecas (got "
            + std::to_string(nelecas) + ")");
    if (!(orb_tol > 0.0) || max_macro < 1)
        throw std::invalid_argument(
            "CASSCF: orb_tol must be positive and max_macro >= 1");
    this->on(ATV::mc::Phase::rotate).add_ref(loop_->rotate);
    this->on(ATV::mc::Phase::casci).add_ref(loop_->casci);
    this->on(ATV::mc::Phase::gradient).add_ref(loop_->gradient);
    this->on(ATV::mc::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

template <typename Method>
CASSCF<Method>::CASSCF(Method& mf, int ncas_in, int nelecas_in,
                       std::vector<double> weights, double orb_tol_in,
                       int max_macro_in)
    : CASSCF(mf, ncas_in, nelecas_in, orb_tol_in, max_macro_in) {
    double sum = 0;
    for (double w : weights) {
        if (!std::isfinite(w) || w < 0)
            throw std::invalid_argument(
                "CASSCF: weights must be finite and nonnegative");
        sum += w;
    }
    if (std::abs(sum - 1) > 1e-12)
        throw std::invalid_argument("CASSCF: weights must sum to one");
    weights_ = std::move(weights);
}

template <typename Method>
CASSCF<Method>::~CASSCF() {
    if (loop_)
        loop_->cycle.reset();
    this->shutdown();
}

template <typename Method>
CASSCF<Method>::PriorEnergy CASSCF<Method>::capture(const Frame& frame) {
    PriorEnergy prior;
    if (frame.meta.contains(kEnergy.key)) {
        prior.energy = true;
        prior.energy_v = frame.meta.get(kEnergy);
    }
    if (frame.meta.contains(kEnergyElectronic.key)) {
        prior.electronic = true;
        prior.electronic_v = frame.meta.get(kEnergyElectronic);
    }
    return prior;
}

template <typename Method>
void CASSCF<Method>::store_energy(Frame& frame, double e_ev, Write write,
                                  const PriorEnergy& prior) {
    if (!frame.meta.contains(kEnergy.key))
        throw std::runtime_error(
            "CASSCF: reference SCF did not publish kEnergy");
    if (write == Write::Accumulate)
        frame.meta.get(kEnergy) = (prior.energy ? prior.energy_v : 0.0) + e_ev;
    else
        frame.meta.get(kEnergy) = e_ev;
    if (!frame.meta.contains(kEnergyElectronic.key))
        return;
    if (write == Write::Accumulate) {
        frame.meta.get(kEnergyElectronic) =
            (prior.electronic ? prior.electronic_v : 0.0) + e_ev;
    } else {
        frame.meta.get(kEnergyElectronic) = e_ev;
    }
}

template <typename Method>
CASSCFResult CASSCF<Method>::finish(Frame& frame, int executed, int cap,
                                    Write write, const PriorEnergy& prior) {
    if (!this->converged()) {
        if (loop_->cycle->bfgs)
            throw std::runtime_error(
                "NEVPT2: CASSCF reference did not converge in "
                + std::to_string(cap) + " iterations");
        throw std::invalid_argument(
            "CASSCF: orbital gradient did not converge in "
            + std::to_string(cap)
            + " macro iterations (orb_tol=" + std::to_string(orb_tol) + ").");
    }
    CasscfCycle& cycle = *loop_->cycle;
    executed_ = executed;
    CASSCFResult result{cycle.e_cas,
                        cycle.e_cas - cycle.e_scf,
                        ncas,
                        nelecas,
                        cycle.ncore,
                        executed,
                        true,
                        {},
                        cycle.root_energies,
                        cycle.orbital_gradient_norm};
    if (!cycle.bfgs && write != Write::Accumulate)
        result.density = cycle.ao_density();
    if (write != Write::None)
        store_energy(frame, result.e_casscf * units::kHartreeInEv, write,
                     prior);
    return result;
}

template <typename Method>
void CASSCF<Method>::require_reference(const char* what) const {
    const Method& mf = *mf_;
    refuse_ks(mf.method_, what);
    if (mf.spin_ == SpinType::RestrictedOpen)
        throw std::invalid_argument(
            std::string(what)
            + ": an ROHF reference is not supported — closed-shell "
              "CASSCF requires RHF.");
    if (mf.spin_ == SpinType::Generalized)
        throw std::invalid_argument(
            std::string(what)
            + ": a GHF (spinor) reference is not supported — "
              "closed-shell CASSCF requires RHF.");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            std::string(what)
            + ": closed-shell RHF reference only — UHF CASSCF is not "
              "implemented (no fallback). Use RHF.");
}

template <typename Method>
CASSCFResult CASSCF<Method>::solve(Frame& frame, Write write, int cap,
                                   cpu::Context* nested,
                                   GradientResult* gradient) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (nested && nested->exec.runtime)
                binding.emplace(*nested->exec.runtime, native);
            return solve(native, write, cap, nested, gradient);
        });
    require_reference("CASSCF::calc_energy");
    if (!(orb_tol > 0.0) || cap < 1)
        throw std::invalid_argument(
            "CASSCF: orb_tol must be positive and max_macro >= 1");
    const PriorEnergy prior = capture(frame);
    Method& mf = *mf_;
    drive_converged(mf, frame, nullptr, "CASSCF::calc_energy");
    const auto* cache = mf.post_hf_coulomb_cache_();
    if (!cache || !cache->coulomb_cache_screening_bound()) {
        mf.materialize_eri_();
        cache = nullptr;
    }
    typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                             mf.energy(), ncas, nelecas, cache, weights_);
    auto result = iterate(frame, write, cap, nested, prior);
    if (gradient) {
        *gradient = internal::casscf_gradient(*loop_->cycle, result.density);
        internal::add_dispersion_forces(frame, mf.d4, *gradient);
        write_gradient(frame, *gradient);
    }
    return result;
}

template <typename Method>
CASSCFResult CASSCF<Method>::iterate(Frame& frame, Write write, int cap,
                                     cpu::Context* nested,
                                     const PriorEnergy& prior) {
    if (nested) {
        const int executed =
            cpu::Driver<ATV::mc::Phase>::run_nested(*nested, frame, cap);
        return finish(frame, executed, cap, write, prior);
    }
    this->setup_pass(frame);
    try {
        int executed = 0;
        for (int it = 0; it < cap; ++it) {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        CASSCFResult result = finish(frame, executed, cap, write, prior);
        this->teardown_pass();
        return result;
    } catch (...) {
        this->teardown_pass();
        throw;
    }
}

template <typename Method>
GradientResult CASSCF<Method>::calc_forces(Frame& frame) {
    if (!weights_.empty())
        throw std::invalid_argument(
            "CASSCF forces require a single unweighted root");
    if (mf_->x2c)
        throw std::invalid_argument(
            "CASSCF forces require a nonrelativistic reference");
    GradientResult gradient;
    solve(frame, Write::None, max_macro, nullptr, &gradient);
    return gradient;
}

template <typename Method>
CASSCFResult CASSCF<Method>::calc_energy(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native);
        });
    return solve(frame, Write::Overwrite, max_macro, nullptr);
}

template <typename Method>
CASSCFResult CASSCF<Method>::calc_energy(const Frame& frame) {
    Frame scratch(frame);
    return calc_energy(scratch);
}

template <typename Method>
int CASSCF<Method>::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                                      int budget) {
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::CASSCF: nested run has no Runtime");
    if (ctx.exec.forces_requested)
        throw std::invalid_argument("CASSCF: nested forces are unsupported. "
                                    "Call standalone forces(frame).");
    const int cap = budget > 0 ? budget : max_macro;
    solve(frame, Write::Accumulate, cap, &ctx);
    return executed_;
}

template <typename Method>
NEVPT2<Method>::NEVPT2(Method& mf) : mf_(&mf) {}

template <typename Method>
NEVPT2Result NEVPT2<Method>::calc_energy(Frame& frame, int ncas, int nelecas) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native, ncas, nelecas);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "NEVPT2::calc_energy");
    if (mf.spin_ == SpinType::RestrictedOpen)
        throw std::invalid_argument("NEVPT2::calc_energy: an ROHF reference is "
                                    "not supported — closed-shell "
                                    "SC-NEVPT2 requires RHF.");
    if (mf.spin_ == SpinType::Generalized)
        throw std::invalid_argument(
            "NEVPT2::calc_energy: a GHF (spinor) reference is not supported — "
            "closed-shell SC-NEVPT2 requires RHF.");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument("NEVPT2::calc_energy: closed-shell RHF "
                                    "reference only — UHF NEVPT2 is not "
                                    "implemented (no fallback). Use RHF.");
    drive_converged(mf, frame, nullptr, "NEVPT2::calc_energy");
    const auto* cache = mf.post_hf_coulomb_cache_();
    xt::xtensor<double, 3> packed;
    if (!cache
        || !cache->expand_unscreened_coulomb(packed,
                                             mf.integral_view_().spherical()))
        mf.materialize_eri_();
    using Reference = CASSCF<Method>;
    Reference reference(mf, ncas, nelecas, std::max(mf.tol, 1e-8), 50);
    typename Reference::Loop::Hold hold(
        *reference.loop_, mf.integral_view_(), mf.determinant(), mf.energy(),
        ncas, nelecas, CasscfCycle::Nevpt2Reference{packed.storage(), mf.tol});
    auto& cycle = *reference.loop_->cycle;
    if (cycle.n_mo > 64)
        throw std::invalid_argument(
            "NEVPT2: determinant strings support at most 64 spatial orbitals");
    const auto cas = reference.iterate(frame, Reference::Write::None,
                                       reference.max_macro, nullptr, {});
    ATV_INFO("[nevpt2] macro={} gradient={:.3e}", cas.iterations,
             cycle.residual());
    return nevpt2_energy(cycle);
}

template <typename Method>
struct CCSD<Method>::Loop {
    using Cycle = std::conditional_t<std::is_same_v<Method, UHF>,
                                     internal::UccsdCycle, CcsdSpatialCycle>;
    using AmpStage = ATV::cpu::scf::AmpStage<Cycle>;
    /// Opens one amplitude cycle and drops it on every exit, including a throw.
    struct Hold {
        Loop* loop = nullptr;

        Hold(Loop& loop_in, const internal::IntegralView& ints,
             const SlaterDeterminant& det, double e_scf_ha, bool use_diis,
             int frozen_count = 0)
            : loop(&loop_in) {
            if constexpr (!std::is_same_v<Method, UHF>)
                loop->cycle = std::make_unique<Cycle>(
                    ints, det, e_scf_ha, use_diis, false, frozen_count);
            else
                loop->cycle =
                    std::make_unique<Cycle>(ints, det, e_scf_ha, use_diis);
        }

        ~Hold() {
            if (loop)
                loop->cycle.reset();
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    std::unique_ptr<Cycle> cycle;
    AmpStage update;
    AmpStage mix;
    AmpStage energy;
    AmpStage check;
    AmplitudeConverged criterion;

    explicit Loop(double tol_in)
        : update(&cycle, AmpStage::Kind::Update, "ccsd", "cpu::scf::CCSD"),
          mix(&cycle, AmpStage::Kind::Mix, "ccsd", "cpu::scf::CCSD"),
          energy(&cycle, AmpStage::Kind::Energy, "ccsd", "cpu::scf::CCSD"),
          check(&cycle, AmpStage::Kind::Check, "ccsd", "cpu::scf::CCSD",
                tol_in),
          criterion(tol_in, "ccsd_amplitude", std::is_same_v<Method, UHF>) {}
};

void internal::validate_uccsd(int frozen, double tol, int max_iter) {
    if (frozen != 0 || !std::isfinite(tol) || tol <= 0 || max_iter < 1)
        throw std::invalid_argument(
            "UCCSD requires frozen=0, positive finite tol and max_iter >= 1");
}

template <typename Method>
CCSD<Method>::CCSD(Method& mf, bool diis_in, int frozen_in, double tol_in,
                   int max_iter_in)
    : diis(diis_in), frozen(frozen_in), tol(tol_in), max_iter(max_iter_in),
      mf_(&mf), loop_(std::make_unique<Loop>(tol_in)) {
    if constexpr (std::is_same_v<Method, UHF>)
        internal::validate_uccsd(frozen, tol, max_iter);
    this->on(ATV::cc::Phase::update).add_ref(loop_->update);
    this->on(ATV::cc::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::cc::Phase::energy).add_ref(loop_->energy);
    this->on(ATV::cc::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

template <typename Method>
CCSD<Method>::~CCSD() {
    if (loop_)
        loop_->cycle.reset();
    this->shutdown();
}

template <typename Method>
CCSD<Method>::PriorEnergy CCSD<Method>::capture(const Frame& frame) {
    PriorEnergy prior;
    if (frame.meta.contains(kEnergy.key)) {
        prior.energy = true;
        prior.energy_v = frame.meta.get(kEnergy);
    }
    if (frame.meta.contains(kEnergyElectronic.key)) {
        prior.electronic = true;
        prior.electronic_v = frame.meta.get(kEnergyElectronic);
    }
    return prior;
}

template <typename Method>
void CCSD<Method>::store_energy(Frame& frame, double e_ev, Write write,
                                const PriorEnergy& prior) {
    if (!frame.meta.contains(kEnergy.key))
        throw std::runtime_error("CCSD: reference SCF did not publish kEnergy");
    if (write == Write::Accumulate)
        frame.meta.get(kEnergy) = (prior.energy ? prior.energy_v : 0.0) + e_ev;
    else
        frame.meta.get(kEnergy) = e_ev;
    if (!frame.meta.contains(kEnergyElectronic.key))
        return;
    if (write == Write::Accumulate) {
        frame.meta.get(kEnergyElectronic) =
            (prior.electronic ? prior.electronic_v : 0.0) + e_ev;
    } else {
        frame.meta.get(kEnergyElectronic) = e_ev;
    }
}

template <typename Method>
CCSDResult CCSD<Method>::finish(Frame& frame, int executed, int cap,
                                Write write, const PriorEnergy& prior) {
    if (!this->converged()) {
        throw std::invalid_argument("CCSD: amplitudes did not converge in "
                                    + std::to_string(cap) + " iterations (tol="
                                    + std::to_string(tol) + ").");
    }
    auto& cycle = *loop_->cycle;
    if constexpr (std::is_same_v<Method, UHF>) {
        l2_ = cycle.residual();
        maximum_ = cycle.maximum;
    }
    const double e_corr = cycle.e_corr;
    const double e_scf = cycle.e_scf;
    const int reported = cycle.trivial ? 0 : executed;
    executed_ = executed;
    last_ = CCSDResult{e_corr, e_scf + e_corr, reported, true};
    if (write != Write::None) {
        store_energy(frame, last_.e_tot * units::kHartreeInEv, write, prior);
    }
    return last_;
}

template <typename Method>
CCSDResult CCSD<Method>::solve_amplitudes(Frame& frame, Write write,
                                          const PriorEnergy& prior, int cap,
                                          cpu::Context* nested) {
    if (!(tol > 0.0) || cap < 1)
        throw std::invalid_argument(
            "CCSD: tol must be positive and max_iter >= 1");
    Method& mf = *mf_;
    typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                             mf.energy(), diis, frozen);
    if (nested) {
        const int executed =
            cpu::Driver<ATV::cc::Phase>::run_nested(*nested, frame, cap);
        return finish(frame, executed, cap, write, prior);
    }
    return walk_amplitudes(frame, write, prior, cap);
}

template <typename Method>
CCSDResult CCSD<Method>::walk_amplitudes(Frame& frame, Write write,
                                         const PriorEnergy& prior, int cap) {
    this->setup_pass(frame);
    try {
        int executed = 0;
        for (int it = 0; it < cap; ++it) {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        const CCSDResult result = finish(frame, executed, cap, write, prior);
        this->teardown_pass();
        return result;
    } catch (...) {
        this->teardown_pass();
        throw;
    }
}

template <typename Method>
CCSDResult CCSD<Method>::calc_energy(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::calc_energy");
    if (mf.spin_ != SpinType::Restricted && !std::is_same_v<Method, UHF>)
        throw std::invalid_argument("CCSD::calc_energy: requires RHF or UHF");
    const PriorEnergy prior = capture(frame);
    // Only the completed UCCSD solve may publish an energy.
    using ReferenceFrame =
        std::conditional_t<std::is_same_v<Method, UHF>, const Frame, Frame>;
    drive_converged(mf, static_cast<ReferenceFrame&>(frame), nullptr,
                    "CCSD::calc_energy");
    mf.materialize_eri_();
    return solve_amplitudes(frame, Write::Overwrite, prior, max_iter, nullptr);
}

template <typename Method>
CCSDResult CCSD<Method>::calc_energy(const Frame& frame) {
    Frame scratch(frame);
    return calc_energy(scratch);
}

template <typename Method>
GradientResult CCSD<Method>::compute_forces(Frame& frame, Write write,
                                            cpu::Context* nested) {
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::calc_forces");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            "CCSD::calc_forces: closed-shell RHF reference only — UCCSD "
            "gradients "
            "are not implemented (no fallback). Use RHF.");
    if (mf.ri != RI::None)
        throw std::invalid_argument(
            "CCSD::calc_forces: RI-CCSD gradients are not implemented — set "
            "ri=RI::None");
    if (frozen != 0)
        throw std::invalid_argument("CCSD::calc_forces: frozen-core CCSD "
                                    "gradients are not implemented — "
                                    "set frozen=0");
    const PriorEnergy prior = capture(frame);
    drive_converged(mf, frame, nullptr, "CCSD::calc_forces");
    mf.materialize_eri_();
    const CCSDResult corr =
        solve_amplitudes(frame, Write::None, prior, max_iter, nested);
    GradientResult gr = internal::ccsd_analytic_forces(
        frame, mf.integral_view_(), mf.determinant(), mf.energy(), corr.e_corr);
    internal::add_dispersion_forces(frame, mf.d4, gr);
    mf.last_grad_ = gr;
    AccReal* __restrict fx = frame.span(kAtom_fx);
    AccReal* __restrict fy = frame.span(kAtom_fy);
    AccReal* __restrict fz = frame.span(kAtom_fz);
    const int natm = static_cast<int>(frame.nlocal());
    for (int A = 0; A < natm; ++A) {
        if (write == Write::Accumulate) {
            fx[A] += gr.forces(A, 0);
            fy[A] += gr.forces(A, 1);
            fz[A] += gr.forces(A, 2);
        } else {
            fx[A] = gr.forces(A, 0);
            fy[A] = gr.forces(A, 1);
            fz[A] = gr.forces(A, 2);
        }
    }
    store_energy(frame, gr.energy, write, prior);
    return gr;
}

template <typename Method>
GradientResult CCSD<Method>::calc_forces(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_forces(native);
        });
    return compute_forces(frame, Write::Overwrite, nullptr);
}

template <typename Method>
int CCSD<Method>::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                                    int budget) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::CCSD: nested run has no Runtime");
    if (ctx.exec.forces_requested) {
        compute_forces(frame, Write::Accumulate, &ctx);
        return executed_;
    }
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::calc_energy");
    if (mf.spin_ != SpinType::Restricted && !std::is_same_v<Method, UHF>)
        throw std::invalid_argument("CCSD::calc_energy: requires RHF or UHF");
    const PriorEnergy prior = capture(frame);
    // Only the completed UCCSD solve may publish an energy.
    using ReferenceFrame =
        std::conditional_t<std::is_same_v<Method, UHF>, const Frame, Frame>;
    drive_converged(mf, static_cast<ReferenceFrame&>(frame), nullptr,
                    "CCSD::calc_energy");
    mf.materialize_eri_();
    const int cap = budget > 0 ? budget : max_iter;
    solve_amplitudes(frame, Write::Accumulate, prior, cap, &ctx);
    return executed_;
}

template <typename Method>
EOMEECCSDResult CCSD<Method>::eom_ee_ccsd(Frame& frame, int n_states) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return eom_ee_ccsd(native, n_states);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::eom_ee_ccsd");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            "CCSD::eom_ee_ccsd: closed-shell RHF reference only — EOM-EE "
            "singlet is not a UHF / ROHF / GHF entry (no fallback). Use RHF.");
    if constexpr (std::is_same_v<Method, UHF>) {
        throw std::invalid_argument("CCSD::eom_ee_ccsd requires RHF");
    } else {
        if (!(tol > 0.0) || max_iter < 1 || frozen != 0)
            throw std::invalid_argument(
                "CCSD::eom_ee_ccsd: needs tol > 0, max_iter >= 1 and frozen=0 "
                "(all electrons correlated)");
        drive_converged(mf, frame, nullptr, "CCSD::eom_ee_ccsd");
        mf.materialize_eri_();
        typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                                 mf.energy(), diis);
        const auto ground = walk_amplitudes(frame, Write::None, {}, max_iter);
        return eom_ee_ccsd_energies(
            spin_orbital_solution(*loop_->cycle,
                                  mf.determinant().orbital_energies(
                                      SlaterDeterminant::Spin::alpha),
                                  ground),
            n_states);
    }
}

template <typename Method>
EOMIPCCSDResult CCSD<Method>::cvs_eom_ip_ccsd(Frame& frame, int n_core,
                                              int n_states)
    requires std::is_same_v<Method, RHF>
{
    return charged<EOMIPCCSDResult>(frame, n_states, n_core);
}

template <typename Method>
EOMIPCCSDResult CCSD<Method>::eom_ip_ccsd(Frame& frame, int n_states) {
    return charged<EOMIPCCSDResult>(frame, n_states, std::nullopt);
}

template <typename Method>
EOMEACCSDResult CCSD<Method>::eom_ea_ccsd(Frame& frame, int n_states) {
    return charged<EOMEACCSDResult>(frame, n_states, std::nullopt);
}

template <typename Method>
template <class Result>
Result CCSD<Method>::charged(Frame& frame, int n_states,
                             std::optional<int> core) {
    if constexpr (!std::is_same_v<Method, RHF>) {
        throw std::invalid_argument(
            "Charged EOM requires a closed-shell RHF reference");
    } else {
        if (core.value_or(1) < 1 || n_states < 1 || frozen != 0
            || !std::isfinite(tol) || tol <= 0 || max_iter < 1)
            throw std::invalid_argument("Charged EOM requires positive counts "
                                        "and tolerance and all-electron CCSD");
        auto& mf = *mf_;
        if (mf.periodic || mf.ri != RI::None || mf.coulomb != Coulomb::Direct
            || !mf.ecp.empty())
            throw std::invalid_argument(
                "Charged EOM requires molecular all-electron RHF with exact "
                "integrals");
        if (units::needs_conversion(frame, "electronic"))
            return units::evaluate_in(frame, "electronic", [&](Frame& native) {
                return charged<Result>(native, n_states, core);
            });
        const auto prior = capture(frame);
        drive_converged(mf, frame, nullptr, "CCSD charged EOM");
        mf.materialize_eri_();
        typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                                 mf.energy(), diis);
        const auto& cycle = *loop_->cycle;
        constexpr bool ip = std::is_same_v<Result, EOMIPCCSDResult>;
        const int pairs = ip ? cycle.no : cycle.nv;
        const int active = core.value_or(pairs);
        const ATV::scf::internal::IpAdcSpace space(
            pairs, ip ? cycle.nv : cycle.no, active);
        if (n_states > space.dimension())
            throw std::invalid_argument("Too many charged EOM states");
        const auto ground =
            walk_amplitudes(frame, Write::None, prior, max_iter);
        const auto& eps =
            mf.determinant().orbital_energies(SlaterDeterminant::Spin::alpha);
        Result result;
        if constexpr (ip)
            result =
                internal::CvsEomIp(cycle.eri, cycle.t1, cycle.t2, eps, active)
                    .solve(n_states);
        else
            result = internal::EomEa(cycle.eri, cycle.t1, cycle.t2, eps)
                         .solve(n_states);
        result.e_corr_ha = cycle.e_corr;
        result.e_ccsd_ha = ground.e_tot;
        result.ccsd_iterations = ground.iterations;
        store_energy(frame, ground.e_tot * units::kHartreeInEv,
                     Write::Overwrite, prior);
        return result;
    }
}

template <typename Method>
EOMSFCCSDResult CCSD<Method>::eom_sf_ccsd(Frame& frame, int n_states,
                                          const SCFInitialGuess* guess) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return eom_sf_ccsd(native, n_states, guess);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CCSD::eom_sf_ccsd");
    if constexpr (!std::is_same_v<Method, UHF>) {
        throw std::invalid_argument(
            "CCSD::eom_sf_ccsd: unrestricted UHF reference required. "
            "Closed-shell EE is CCSD::eom_ee_ccsd.");
    } else {
        drive_converged(mf, frame, guess, "CCSD::eom_sf_ccsd");
        mf.materialize_eri_();
        typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                                 mf.energy(), diis);
        auto& solution = loop_->cycle->solution;
        solution.result = walk_amplitudes(frame, Write::None, {}, max_iter);
        return eom_sf_ccsd_energies(solution, n_states);
    }
}

template <typename Method>
CCSDTResult CCSD<Method>::ccsd_t(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(
            frame, "electronic", [&](Frame& native) { return ccsd_t(native); });
    Method& mf = *mf_;
    if (!(tol > 0) || !std::isfinite(tol) || max_iter < 1)
        throw std::invalid_argument(
            "CCSD: invalid tolerance or iteration limit");
    refuse_ks(mf.method_, "CCSD::ccsd_t");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            "CCSD::ccsd_t: closed-shell RHF reference only — UHF / ROHF / GHF "
            "CCSD(T) is not implemented (no fallback). Use RHF.");
    drive_converged(mf, frame, nullptr, "CCSD::ccsd_t");
    mf.materialize_eri_();
    if constexpr (!std::is_same_v<Method, UHF>) {
        typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                                 mf.energy(), diis, frozen);
        const auto cc = walk_amplitudes(frame, Write::None, {}, max_iter);
        const double t = loop_->cycle->triples();
        store_energy(frame, (cc.e_tot + t) * units::kHartreeInEv,
                     Write::Overwrite, {});
        return {cc.e_corr + t, cc.e_tot + t, cc.e_corr, t,
                cc.iterations, cc.converged};
    } else
        throw std::invalid_argument("CCSD(T) requires RHF");
}

template <typename Method>
struct CC2<Method>::Loop {
    using AmpStage = ATV::cpu::scf::AmpStage<CcsdSpatialCycle>;
    struct Hold {
        Loop* loop = nullptr;

        Hold(Loop& loop_in, const internal::IntegralView& ints,
             const SlaterDeterminant& det, double e_scf_ha, bool use_diis)
            : loop(&loop_in) {
            loop->cycle = std::make_unique<CcsdSpatialCycle>(
                ints, det, e_scf_ha, use_diis, /*cc2_on=*/true);
        }

        ~Hold() {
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
    AmplitudeConverged criterion;

    explicit Loop(double tol_in)
        : update(&cycle, AmpStage::Kind::Update, "cc2", "cpu::scf::CC2"),
          mix(&cycle, AmpStage::Kind::Mix, "cc2", "cpu::scf::CC2"),
          energy(&cycle, AmpStage::Kind::Energy, "cc2", "cpu::scf::CC2"),
          check(&cycle, AmpStage::Kind::Check, "cc2", "cpu::scf::CC2"),
          criterion(tol_in, "cc2_amplitude") {}
};

template <typename Method>
CC2<Method>::CC2(Method& mf, bool diis_in, double tol_in, int max_iter_in)
    : diis(diis_in), tol(tol_in), max_iter(max_iter_in), mf_(&mf),
      loop_(std::make_unique<Loop>(tol_in)) {
    this->on(ATV::cc::Phase::update).add_ref(loop_->update);
    this->on(ATV::cc::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::cc::Phase::energy).add_ref(loop_->energy);
    this->on(ATV::cc::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

template <typename Method>
CC2<Method>::~CC2() {
    if (loop_)
        loop_->cycle.reset();
    this->shutdown();
}

template <typename Method>
CC2<Method>::PriorEnergy CC2<Method>::capture(const Frame& frame) {
    PriorEnergy prior;
    if (frame.meta.contains(kEnergy.key)) {
        prior.energy = true;
        prior.energy_v = frame.meta.get(kEnergy);
    }
    if (frame.meta.contains(kEnergyElectronic.key)) {
        prior.electronic = true;
        prior.electronic_v = frame.meta.get(kEnergyElectronic);
    }
    return prior;
}

template <typename Method>
void CC2<Method>::store_energy(Frame& frame, double e_ev, Write write,
                               const PriorEnergy& prior) {
    if (!frame.meta.contains(kEnergy.key))
        throw std::runtime_error("CC2: reference SCF did not publish kEnergy");
    if (write == Write::Accumulate)
        frame.meta.get(kEnergy) = (prior.energy ? prior.energy_v : 0.0) + e_ev;
    else
        frame.meta.get(kEnergy) = e_ev;
    if (!frame.meta.contains(kEnergyElectronic.key))
        return;
    if (write == Write::Accumulate) {
        frame.meta.get(kEnergyElectronic) =
            (prior.electronic ? prior.electronic_v : 0.0) + e_ev;
    } else {
        frame.meta.get(kEnergyElectronic) = e_ev;
    }
}

template <typename Method>
CC2Result CC2<Method>::finish(Frame& frame, int executed, int cap, Write write,
                              const PriorEnergy& prior) {
    if (!this->converged()) {
        throw std::invalid_argument("CC2: amplitudes did not converge in "
                                    + std::to_string(cap) + " iterations (tol="
                                    + std::to_string(tol) + ").");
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
void CC2<Method>::require_reference(const char* what) const {
    const Method& mf = *mf_;
    refuse_ks(mf.method_, what);
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            std::string(what)
            + ": closed-shell RHF reference only — UHF / ROHF / GHF CC2 "
              "is not implemented (no fallback). Use RHF.");
}

template <typename Method>
CC2Result CC2<Method>::solve(Frame& frame, Write write, int cap,
                             cpu::Context* nested) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (nested && nested->exec.runtime)
                binding.emplace(*nested->exec.runtime, native);
            return solve(native, write, cap, nested);
        });
    require_reference("CC2::calc_energy");
    if (!(tol > 0.0) || cap < 1)
        throw std::invalid_argument(
            "CC2: tol must be positive and max_iter >= 1");
    const PriorEnergy prior = capture(frame);
    Method& mf = *mf_;
    drive_converged(mf, frame, nullptr, "CC2::calc_energy");
    mf.materialize_eri_();
    typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                             mf.energy(), diis);
    if (nested) {
        const int executed =
            cpu::Driver<ATV::cc::Phase>::run_nested(*nested, frame, cap);
        return finish(frame, executed, cap, write, prior);
    }
    return walk_amplitudes(frame, write, prior, cap);
}

template <typename Method>
CC2Result CC2<Method>::walk_amplitudes(Frame& frame, Write write,
                                       const PriorEnergy& prior, int cap) {
    this->setup_pass(frame);
    try {
        int executed = 0;
        for (int it = 0; it < cap; ++it) {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        const CC2Result result = finish(frame, executed, cap, write, prior);
        this->teardown_pass();
        return result;
    } catch (...) {
        this->teardown_pass();
        throw;
    }
}

template <typename Method>
CC2Result CC2<Method>::calc_energy(Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return calc_energy(native);
        });
    return solve(frame, Write::Overwrite, max_iter, nullptr);
}

template <typename Method>
CC2Result CC2<Method>::calc_energy(const Frame& frame) {
    Frame scratch(frame);
    return calc_energy(scratch);
}

template <typename Method>
int CC2<Method>::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                                   int budget) {
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::CC2: nested run has no Runtime");
    if (ctx.exec.forces_requested)
        throw std::invalid_argument(
            "CC2: nuclear forces are not implemented — this method "
            "provides energy only");
    const int cap = budget > 0 ? budget : max_iter;
    solve(frame, Write::Accumulate, cap, &ctx);
    return executed_;
}

template <typename Method>
EOMCC2Result CC2<Method>::eom_cc2(Frame& frame, int n_states) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            return eom_cc2(native, n_states);
        });
    Method& mf = *mf_;
    refuse_ks(mf.method_, "CC2::eom_cc2");
    if (mf.spin_ != SpinType::Restricted)
        throw std::invalid_argument(
            "CC2::eom_cc2: closed-shell RHF reference only — EOM-CC2 is the "
            "cc2=True EOM-EE singlet, not a UHF / ROHF / GHF entry (no "
            "fallback). Use RHF.");
    if (!(tol > 0.0) || max_iter < 1)
        throw std::invalid_argument(
            "CC2::eom_cc2: tol must be positive and max_iter >= 1");
    drive_converged(mf, frame, nullptr, "CC2::eom_cc2");
    mf.materialize_eri_();
    typename Loop::Hold hold(*loop_, mf.integral_view_(), mf.determinant(),
                             mf.energy(), diis);
    const CC2Result ground = walk_amplitudes(frame, Write::None, {}, max_iter);
    return eom_cc2_energies(
        spin_orbital_solution(
            *loop_->cycle,
            mf.determinant().orbital_energies(SlaterDeterminant::Spin::alpha),
            {ground.e_corr, ground.e_tot, ground.iterations, ground.converged}),
        n_states);
}

#define ATV_INST_POSTHF(T)                                                     \
    template class MP2<T>;                                                     \
    template class MP3<T>;                                                     \
    template class MP4<T>;                                                     \
    template class FCI<T>;                                                     \
    template class CASCI<T>;                                                   \
    template class CASSCF<T>;                                                  \
    template class NEVPT2<T>;                                                  \
    template class CCSD<T>;                                                    \
    template class CC2<T>;

ATV_INST_POSTHF(RHF)
ATV_INST_POSTHF(ROHF)
ATV_INST_POSTHF(UHF)
ATV_INST_POSTHF(GHF)
ATV_INST_POSTHF(RKS)
ATV_INST_POSTHF(UKS)
ATV_INST_POSTHF(ROKS)

#undef ATV_INST_POSTHF

} // namespace scf
} // namespace cpu
} // namespace ATV
