#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/kuhf.cpp
/// @brief cpu::scf::KUHF — Driver<scf::Phase> over the FFTDF kernel.
///
/// Integer filling requires stable energy and orbital stationarity.

#include "atomiverse/cpu/scf/kuhf.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::scf
{
namespace
{

using internal::KuhfCycleOwner;

KuhfCycleOwner* require_cycle(KuhfCycleOwner* cycle)
{
    if (!cycle || !*cycle)
        throw std::runtime_error("cpu::scf::KUHF: SCF cycle is not open");
    return cycle;
}

/// One plan op for every SCF phase. Mix is the identity (`diis=None`).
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

    Stage(KuhfCycleOwner* cycle, Kind kind) : cycle_(cycle), kind_(kind) {}

    [[nodiscard]] std::string name() const override
    {
        switch (kind_)
        {
        case Kind::Fock:
            return "kuhf_fock";
        case Kind::Mix:
            return "kuhf_mix";
        case Kind::Diag:
            return "kuhf_diagonalize";
        case Kind::Density:
            return "kuhf_density";
        case Kind::Check:
            return "kuhf_check";
        }
        throw std::logic_error("cpu::scf::KUHF: unknown stage");
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        if (!ctx.at(phase_of(kind_)) || kind_ == Kind::Mix)
            return;
        auto& cycle = **require_cycle(cycle_);
        if (kind_ == Kind::Fock)
        {
            // KUHF.get_veff: J = Ja+Jb, vhf = J−K, then energy_elec.
            internal::kuhf_cycle_fock(cycle);
            return;
        }
        if (kind_ == Kind::Diag)
        {
            internal::kuhf_cycle_diagonalize(cycle);
            return;
        }
        if (kind_ == Kind::Density)
        {
            internal::kuhf_cycle_density(cycle);
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error("cpu::scf::KUHF: check stage has no ConvergenceMetrics");
        const double ha = internal::kuhf_cycle_energy(cycle);
        const double dha = internal::kuhf_cycle_delta(cycle);
        ctx.runtime.loop.metrics->residual = internal::kuhf_cycle_residual(cycle);
        ctx.runtime.loop.metrics->energy = ha * units::kHartreeInEv;
        ctx.runtime.loop.metrics->energy_change = dha * units::kHartreeInEv;
    }

  private:
    static ATV::scf::Phase phase_of(Kind kind)
    {
        switch (kind)
        {
        case Kind::Fock:
            return ATV::scf::Phase::fock;
        case Kind::Mix:
            return ATV::scf::Phase::mix;
        case Kind::Diag:
            return ATV::scf::Phase::diagonalize;
        case Kind::Density:
            return ATV::scf::Phase::density;
        case Kind::Check:
            return ATV::scf::Phase::check;
        }
        throw std::logic_error("cpu::scf::KUHF: unknown stage");
    }

    KuhfCycleOwner* cycle_ = nullptr;
    Kind kind_ = Kind::Fock;
};

/// @brief Check energy and the joint occupied-virtual orbital gradient.
class EnergyDelta : public cpu::Criterion
{
  public:
    explicit EnergyDelta(double tol_ha) : tol_ev_(tol_ha * units::kHartreeInEv) {}

    [[nodiscard]] std::string name() const override { return "kuhf_energy_delta"; }

    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    ATV::Verdict verdict(const cpu::LoopState& s) override
    {
        if (s.metrics.energy_change < tol_ev_ && s.metrics.residual < 1e-8)
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    double tol_ev_ = 0.0;
};

} // namespace

struct KUHF::Loop
{
    internal::KuhfCycleOwner cycle{nullptr, &internal::kuhf_cycle_delete};
    Stage fock;
    Stage mix;
    Stage diag;
    Stage density;
    Stage check;
    EnergyDelta criterion;

    explicit Loop(double tol_ha)
        : fock(&cycle, Stage::Kind::Fock), mix(&cycle, Stage::Kind::Mix), diag(&cycle, Stage::Kind::Diag),
          density(&cycle, Stage::Kind::Density), check(&cycle, Stage::Kind::Check), criterion(tol_ha)
    {
    }
};

KUHF::KUHF(BasisSet basis_in, int n_alpha_in, int n_beta_in, int charge_in, double tol_in, int max_iter_in)
    : basis_(basis_in), n_alpha_(n_alpha_in), n_beta_(n_beta_in), charge_(charge_in), tol_(tol_in),
      max_iter_(max_iter_in), loop_(std::make_unique<Loop>(tol_))
{
    if (!(tol_ > 0) || !std::isfinite(tol_) || max_iter_ < 1)
        throw std::invalid_argument("KUHF: tol must be finite and > 0, max_iter at least 1");
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

void KUHF::set_fft_mesh(std::array<int, 3> mesh)
{
    internal::require_full_mesh(k_points_, "KUHF", mesh);
    if (mesh != fft_mesh_)
    {
        fft_mesh_ = mesh;
        invalidate_result();
    }
}

void KUHF::set_k_points(const ATV::electronic::MonkhorstPack& mesh)
{
    internal::require_full_mesh(mesh, "KUHF", fft_mesh_);
    if (mesh != k_points_)
    {
        k_points_ = mesh;
        invalidate_result();
    }
}

void KUHF::invalidate_result()
{
    status_.reset();
    metrics_ = {};
    energy_ha_ = 0;
    iterations_ = 0;
}

// NOLINTNEXTLINE(bugprone-exception-escape): destroying a driver while it dispatches has to end the program
KUHF::~KUHF()
{
    if (loop_)
        loop_->cycle.reset();
    // Drop built stages while the heap loop is still alive.
    this->shutdown();
}

// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime has to end the program
KUHF::KUHF(KUHF&&) noexcept = default;

void KUHF::destroy_on(cpu::Runtime& rt)
{
    if (loop_)
        loop_->cycle.reset();
    cpu::Driver<ATV::scf::Phase>::destroy_on(rt);
}

void KUHF::commit(Frame& frame, int executed, int cap, Write write, GradientResult* forces)
{
    if (!this->converged())
    {
        const double last = internal::kuhf_cycle_energy(*loop_->cycle);
        throw std::runtime_error("KUHF: SCF did not converge in " + std::to_string(cap) +
                                 " iterations (last |energy| = " + std::to_string(last) + " Ha)");
    }
    if (write == Write::Stress)
        internal::publish_kpoint_stress(frame, *loop_->cycle);
    if (forces)
    {
        *forces = internal::kuhf_cycle_forces(*loop_->cycle);
        internal::publish_kpoint_forces(frame, *forces, write == Write::Accumulate);
    }
    energy_ha_ = internal::kuhf_cycle_energy(*loop_->cycle);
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

void KUHF::solve(Frame& frame, Write write, GradientResult* forces)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { solve(native, write, forces); });
        return;
    }
    this->setup_pass(frame);
    try
    {
        loop_->cycle = internal::kuhf_cycle_open(frame, basis_, k_points_, n_alpha_, n_beta_, charge_, fft_mesh_,
                                                 write == Write::Stress ? internal::KpointDerivative::Stress
                                                 : forces               ? internal::KpointDerivative::Forces
                                                                        : internal::KpointDerivative::None);
        const ATV::detail::ScopeExit release([this] { loop_->cycle.reset(); });
        int executed = 0;
        for (int it = 0; it < max_iter_; ++it)
        {
            this->mutable_outer_status().reset();
            this->step_once(it);
            ++executed;
            if (this->poll_criteria_(it) != ATV::Verdict::Continue)
                break;
        }
        commit(frame, executed, max_iter_, write, forces);
        this->teardown_pass();
    }
    catch (...)
    {
        this->teardown_pass();
        throw;
    }
}

ATV::electronic::EnergyResult KUHF::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    solve(scratch, Write::None);
    return {energy_ha_, this->converged(), iterations_};
}

ATV::electronic::EnergyResult KUHF::calc_energy(Frame& frame)
{
    solve(frame, Write::Overwrite);
    return {energy_ha_, this->converged(), iterations_};
}

BigInt KUHF::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    }
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::KUHF: nested run has no Runtime");
    loop_->cycle = internal::kuhf_cycle_open(frame, basis_, k_points_, n_alpha_, n_beta_, charge_, fft_mesh_,
                                             ctx.exec.forces_requested ? internal::KpointDerivative::Forces
                                                                       : internal::KpointDerivative::None);
    const ATV::detail::ScopeExit release([this] { loop_->cycle.reset(); });
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter_;
    const auto executed = static_cast<int>(cpu::Driver<ATV::scf::Phase>::run_nested(ctx, frame, cap));
    GradientResult result;
    commit(frame, executed, cap, Write::Accumulate, ctx.exec.forces_requested ? &result : nullptr);
    return executed;
}

std::array<double, 6> KUHF::calc_stress(Frame& frame)
{
    solve(frame, Write::Stress);
    return internal::kpoint_pressure(frame);
}

GradientResult KUHF::calc_forces(Frame& frame)
{
    GradientResult result;
    solve(frame, Write::Overwrite, &result);
    return result;
}

} // namespace ATV::cpu::scf
