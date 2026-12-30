#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/complex_ghf.cpp
/// @brief cpu::scf::ComplexGHF — Driver<scf::Phase> over the spinor kernel.
///
/// Convergence requires two successive small energy changes and a small
/// occupied–virtual residual on the current unmixed Fock.
/// The method does not assign convergence.

#include "atomiverse/cpu/scf/complex_ghf.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/complex_ghf.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::scf
{
namespace
{

using internal::ComplexGhfCycleOwner;

ComplexGhfCycleOwner* require_cycle(ComplexGhfCycleOwner* cycle)
{
    if (!cycle || !*cycle)
        throw std::runtime_error("cpu::scf::ComplexGHF: SCF cycle is not open");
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

    Stage(ComplexGhfCycleOwner* cycle, Kind kind) : cycle_(cycle), kind_(kind) {}

    [[nodiscard]] std::string name() const override
    {
        switch (kind_)
        {
        case Kind::Fock:
            return "complex_ghf_fock";
        case Kind::Mix:
            return "complex_ghf_mix";
        case Kind::Diag:
            return "complex_ghf_diagonalize";
        case Kind::Density:
            return "complex_ghf_density";
        case Kind::Check:
            return "complex_ghf_check";
        }
        throw std::logic_error("cpu::scf::ComplexGHF: unknown stage");
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        // Bound to one phase, so the runtime only calls this on that phase.
        auto& cycle = **require_cycle(cycle_);
        if (kind_ == Kind::Fock)
        {
            // GHF.get_jk / get_veff, then hf.energy_elec + energy_tot.
            internal::complex_ghf_cycle_fock(cycle);
            return;
        }
        if (kind_ == Kind::Mix)
        {
            internal::complex_ghf_cycle_mix(cycle);
            return;
        }
        if (kind_ == Kind::Diag)
        {
            internal::complex_ghf_cycle_diagonalize(cycle);
            return;
        }
        if (kind_ == Kind::Density)
        {
            internal::complex_ghf_cycle_density(cycle);
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error("cpu::scf::ComplexGHF: check stage has no ConvergenceMetrics");
        const double ha = internal::complex_ghf_cycle_energy(cycle);
        const double dha = internal::complex_ghf_cycle_delta(cycle);
        ctx.runtime.loop.metrics->residual = internal::complex_ghf_cycle_residual(cycle);
        ctx.runtime.loop.metrics->energy = ha * units::kHartreeInEv;
        ctx.runtime.loop.metrics->energy_change = dha * units::kHartreeInEv;
    }

  private:
    ComplexGhfCycleOwner* cycle_ = nullptr;
    Kind kind_ = Kind::Fock;
};

/// @brief Two successive |ΔE| steps. Matches the previous spinor gate:
///        one close step is not enough. Does not write loop status.
class EnergyDelta : public cpu::Criterion
{
  public:
    EnergyDelta(double tol_ha, double residual) : tol_ev_(tol_ha * units::kHartreeInEv), residual_(residual) {}

    [[nodiscard]] std::string name() const override { return "complex_ghf_energy_delta"; }

    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    /// @brief Forget history so the next solve starts on its first energy.
    void reset_history()
    {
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
    double residual_;
    bool seen_ = false;
    bool was_close_ = false;
};

} // namespace

struct ComplexGHF::Loop
{
    /// Opens one SCF cycle and drops it on every exit, including a throw.
    struct Hold
    {
        Loop* loop = nullptr;

        Hold(Loop& loop_in, const Frame& frame, BasisSet basis, int charge, bool x2c) : loop(&loop_in)
        {
            loop->criterion.reset_history();
            loop->cycle = internal::complex_ghf_cycle_open(frame, basis, charge, x2c);
        }

        ~Hold()
        {
            if (loop)
                loop->cycle.reset();
        }

        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
    };

    internal::ComplexGhfCycleOwner cycle{nullptr, &internal::complex_ghf_cycle_delete};
    Stage fock;
    Stage mix;
    Stage diag;
    Stage density;
    Stage check;
    EnergyDelta criterion;

    Loop(double tol_ha, double residual)
        : fock(&cycle, Stage::Kind::Fock), mix(&cycle, Stage::Kind::Mix), diag(&cycle, Stage::Kind::Diag),
          density(&cycle, Stage::Kind::Density), check(&cycle, Stage::Kind::Check), criterion(tol_ha, residual)
    {
    }
};

ComplexGHF::ComplexGHF(BasisSet basis_in, int charge_in, double tol_in, int max_iter_in, bool x2c_in,
                       std::optional<double> residual)
    : basis_(basis_in), charge_(charge_in), tol_(tol_in), max_iter_(max_iter_in), x2c_(x2c_in),
      residual_tol_(residual.value_or(std::sqrt(tol_))), loop_(std::make_unique<Loop>(tol_, residual_tol_))
{
    if (!(tol_ > 0) || !std::isfinite(tol_) || max_iter_ < 1)
        throw std::invalid_argument("ComplexGHF: tol must be finite and > 0, max_iter at least 1");
    if (!(residual_tol_ > 0.) || !std::isfinite(residual_tol_))
        throw std::invalid_argument("ComplexGHF: residual must be finite and > 0");
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

// NOLINTNEXTLINE(bugprone-exception-escape): destroying a driver while it dispatches has to end the program
ComplexGHF::~ComplexGHF()
{
    if (loop_)
        loop_->cycle.reset();
    // Drop built stages while the heap loop is still alive.
    this->shutdown();
}

// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime has to end the program
ComplexGHF::ComplexGHF(ComplexGHF&&) noexcept = default;

void ComplexGHF::destroy_on(cpu::Runtime& rt)
{
    if (loop_)
        loop_->cycle.reset();
    cpu::Driver<ATV::scf::Phase>::destroy_on(rt);
}

void ComplexGHF::commit(Frame& frame, int executed, int cap, Write write)
{
    const double last = internal::complex_ghf_cycle_energy(*loop_->cycle);
    if (!this->converged())
    {
        throw std::runtime_error("ComplexGHF: SCF did not converge in " + std::to_string(cap) +
                                 " iterations (last |energy| = " + std::to_string(last) + " Ha)");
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

void ComplexGHF::solve(Frame& frame, Write write)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { solve(native, write); });
        return;
    }
    const cpu::internal::OpenPositions open(frame);
    this->setup_pass(frame);
    try
    {
        Loop::Hold hold(*loop_, frame, basis_, charge_, x2c_);
        int executed = 0;
        for (int it = 0; it < max_iter_; ++it)
        {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        commit(frame, executed, max_iter_, write);
        this->teardown_pass();
    }
    catch (...)
    {
        this->teardown_pass();
        throw;
    }
}

ATV::electronic::EnergyResult ComplexGHF::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    solve(scratch, Write::None);
    return {energy_ha_, this->converged(), iterations_};
}

ATV::electronic::EnergyResult ComplexGHF::calc_energy(Frame& frame)
{
    solve(frame, Write::Overwrite);
    return {energy_ha_, this->converged(), iterations_};
}

BigInt ComplexGHF::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    }
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::ComplexGHF: nested run has no Runtime");
    const cpu::internal::OpenPositions open(frame);
    Loop::Hold hold(*loop_, frame, basis_, charge_, x2c_);
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter_;
    const auto executed = static_cast<int>(cpu::Driver<ATV::scf::Phase>::run_nested(ctx, frame, cap));
    commit(frame, executed, cap, Write::Accumulate);
    return executed;
}

GradientResult ComplexGHF::calc_forces(Frame& /*frame*/)
{
    throw std::runtime_error("ComplexGHF::calc_forces: analytic complex-spinor nuclear forces are "
                             "not "
                             "implemented (missing kernel complex_ghf_nuclear_forces)");
}

} // namespace ATV::cpu::scf
