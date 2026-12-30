#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/dhf.cpp
/// @brief cpu::scf::DHF — Driver<scf::Phase> over the Dirac–Coulomb kernel.
///
/// The criterion checks two successive energy changes and
/// the current occupied–virtual Fock norm before CDIIS mixing.
/// The method does not assign convergence.

#include "atomiverse/cpu/scf/dhf.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/dhf.h"
#include "atomiverse/cpu/scf/internal/dhf_attraction.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::scf
{
namespace
{

using Cycle = internal::DhfCycle;
using CyclePtr = std::unique_ptr<Cycle>;

CyclePtr* require_cycle(CyclePtr* cycle)
{
    if (!cycle || !*cycle)
        throw std::runtime_error("cpu::scf::DHF: SCF cycle is not open");
    return cycle;
}

/// One plan op for every SCF phase. Mix is CDIIS (`hf.get_fock`).
class Stage : public cpu::Component
{
  public:
    enum class Kind
    {
        Fock,
        Mix,
        Diag,
        Density,
        Check
    };

    Stage(CyclePtr* cycle, Kind kind) : cycle_(cycle), kind_(kind) {}

    [[nodiscard]] std::string name() const override
    {
        switch (kind_)
        {
        case Kind::Fock:
            return "dhf_fock";
        case Kind::Mix:
            return "dhf_mix";
        case Kind::Diag:
            return "dhf_diagonalize";
        case Kind::Density:
            return "dhf_density";
        case Kind::Check:
            return "dhf_check";
        }
        throw std::logic_error("cpu::scf::DHF: unknown stage");
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        // Bound to one phase, so the runtime only calls this on that phase.
        auto& cycle = **require_cycle(cycle_);
        if (kind_ == Kind::Fock)
        {
            // Build J and K for the selected interaction before measuring energy.
            cycle.fock();
            return;
        }
        if (kind_ == Kind::Mix)
        {
            cycle.mix();
            return;
        }
        if (kind_ == Kind::Diag)
        {
            cycle.diagonalize();
            return;
        }
        if (kind_ == Kind::Density)
        {
            cycle.density();
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error("cpu::scf::DHF: check stage has no ConvergenceMetrics");
        ctx.runtime.loop.metrics->residual = cycle.gradient();
        const double ha = cycle.energy();
        const double dha = cycle.delta();
        ctx.runtime.loop.metrics->energy = ha * units::kHartreeInEv;
        ctx.runtime.loop.metrics->energy_change = dha * units::kHartreeInEv;
    }

  private:
    CyclePtr* cycle_ = nullptr;
    Kind kind_ = Kind::Fock;
};

/// @brief Two successive |ΔE| steps. Matches the previous Dirac gate:
///        one close step is not enough. Does not write loop status.
class EnergyDelta : public cpu::Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "dhf_energy_delta"; }

    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    /// @brief Forget history so the next solve starts on its first energy.
    void reset_history(const DHF& method)
    {
        tol_ev_ = method.tol() * units::kHartreeInEv;
        residual_ = method.residual().value_or(std::sqrt(method.tol()));
        seen_ = false;
        was_close_ = false;
    }

    ATV::Verdict verdict(const cpu::LoopState& s) override
    {
        const bool close = seen_ && s.metrics.energy_change < tol_ev_;
        const bool done = close && was_close_ && s.metrics.residual < residual_;
        was_close_ = close;
        seen_ = true;
        if (done)
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    double tol_ev_ = 0.0;
    double residual_ = 0.;
    bool seen_ = false;
    bool was_close_ = false;
};

} // namespace

struct DHF::Loop
{
    /// Opens one SCF cycle and drops it on every exit, including a throw.
    struct Hold
    {
        Loop* loop = nullptr;

        Hold(Loop& loop_in, const Frame& frame, const DHF& method, bool forces) : loop(&loop_in)
        {
            if (forces && method.gaunt())
                throw std::runtime_error("DHF: forces require the Gaunt interaction to be disabled");
            if (forces && !method.nuclear_exponents().empty())
                throw std::runtime_error("DHF: forces require point nuclei");
            if (forces && !method.with_ssss())
                throw std::runtime_error("DHF: forces require the (SS|SS) interaction");
            loop->criterion.reset_history(method);
            loop->cycle = std::make_unique<Cycle>(frame, method.basis(), method.charge(), method.nuclear_exponents(),
                                                  forces, method.with_ssss(), method.gaunt());
        }

        ~Hold()
        {
            if (loop)
                loop->cycle.reset();
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    CyclePtr cycle;
    Stage fock;
    Stage mix;
    Stage diag;
    Stage density;
    Stage check;
    EnergyDelta criterion;

    Loop()
        : fock(&cycle, Stage::Kind::Fock), mix(&cycle, Stage::Kind::Mix), diag(&cycle, Stage::Kind::Diag),
          density(&cycle, Stage::Kind::Density), check(&cycle, Stage::Kind::Check)
    {
    }
};

DHF::DHF(BasisSet basis_in, int charge_in, double tol_in, int max_iter_in, std::map<int, double> nuclear_exponents_in,
         std::optional<double> residual_in, std::optional<bool> with_ssss_in)
    : basis_(basis_in), charge_(charge_in), max_iter_(max_iter_in), nuclear_exponents_(std::move(nuclear_exponents_in)),
      with_ssss_(with_ssss_in), loop_(std::make_unique<Loop>())
{
    if (max_iter_ < 1)
        throw std::invalid_argument("DHF: max_iter must be at least 1");
    set_convergence(tol_in, residual_in);
    for (const auto& [z, exponent] : nuclear_exponents_)
    {
        if (z < 1 || z > 118 || !std::isfinite(exponent) || exponent <= 0)
        {
            throw std::invalid_argument(
                "DHF: nuclear_exponents requires Z in 1..118 and finite positive exponents in Bohr^-2");
        }
    }
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

void DHF::set_convergence(double tol, std::optional<double> residual)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument("DHF: tol must be finite and positive");
    if (residual && (!std::isfinite(*residual) || *residual <= 0))
        throw std::invalid_argument("DHF: residual must be finite and positive");
    tol_ = tol;
    residual_ = residual;
}

// NOLINTNEXTLINE(bugprone-exception-escape): destroying a driver while it dispatches has to end the program
DHF::~DHF()
{
    if (loop_)
        loop_->cycle.reset();
    // Drop built stages while the heap loop is still alive.
    this->shutdown();
}

// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime has to end the program
DHF::DHF(DHF&&) noexcept = default;

void DHF::set_gaunt(bool enabled)
{
    if (loop_->cycle)
        throw std::logic_error("DHF: cannot change Gaunt interaction during SCF");
    gaunt_ = enabled;
}

void DHF::destroy_on(cpu::Runtime& rt)
{
    if (loop_)
        loop_->cycle.reset();
    cpu::Driver<ATV::scf::Phase>::destroy_on(rt);
}

void DHF::commit(Frame& frame, int executed, int cap, Write write, GradientResult* result)
{
    const double last = loop_->cycle->energy();
    if (!this->converged())
    {
        throw std::runtime_error("DHF: SCF did not converge in " + std::to_string(cap) +
                                 " iterations (last |energy| = " + std::to_string(last) + " Ha)");
    }
    if (result)
    {
        *result = GradientResult{FromHartreeBohr{}, loop_->cycle->nuclear_gradient(), last};
        int d = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            auto column = frame.span(key);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                const double f = result->forces(i, d);
                if (write == Write::Accumulate)
                {
                    column[i] += f;
                }
                else
                {
                    column[i] = f;
                }
            }
            ++d;
        }
    }
    energy_ha_ = last;
    iterations_ = executed;
    if (write == Write::None)
        return;
    const double e_ev = energy_ha_ * units::kHartreeInEv;
    if (write == Write::Accumulate)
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

void DHF::solve(Frame& frame, Write write, GradientResult* result)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { solve(native, write, result); });
        return;
    }
    const cpu::internal::OpenPositions open(frame);
    this->setup_pass(frame);
    try
    {
        Loop::Hold hold(*loop_, frame, *this, result != nullptr);
        int executed = 0;
        for (int it = 0; it < max_iter_; ++it)
        {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        commit(frame, executed, max_iter_, write, result);
        this->teardown_pass();
    }
    catch (...)
    {
        this->teardown_pass();
        throw;
    }
}

ATV::electronic::EnergyResult DHF::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    solve(scratch, Write::None);
    return {energy_ha_, this->converged(), iterations_};
}

ATV::electronic::EnergyResult DHF::calc_energy(Frame& frame)
{
    solve(frame, Write::Overwrite);
    return {energy_ha_, this->converged(), iterations_};
}

BigInt DHF::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::DHF: nested run has no Runtime");
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    }
    const cpu::internal::OpenPositions open(frame);
    Loop::Hold hold(*loop_, frame, *this, ctx.exec.forces_requested);
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter_;
    const auto executed = static_cast<int>(cpu::Driver<ATV::scf::Phase>::run_nested(ctx, frame, cap));
    GradientResult result;
    commit(frame, executed, cap, Write::Accumulate, ctx.exec.forces_requested ? &result : nullptr);
    return executed;
}

std::pair<linalg::CplxMatrix, linalg::CplxMatrix> DHF::nuclear_attraction(const Frame& frame) const
{
    auto native = units::needs_conversion(frame, "electronic") ? units::convert(frame, "electronic") : Frame(frame);
    const cpu::internal::OpenPositions open(native);
    const internal::IntegralWorkspace pack{native, basis_, charge_, false, {}, {}, false, true};
    const auto u = internal::dhf_spinors(pack.view());
    return internal::dhf_attraction(pack.view(), u, nuclear_exponents_);
}

GradientResult DHF::calc_forces(Frame& frame)
{
    GradientResult result;
    solve(frame, Write::Overwrite, &result);
    return result;
}

} // namespace ATV::cpu::scf
