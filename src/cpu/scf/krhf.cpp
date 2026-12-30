#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/units/frame.h"
/// @file cpu/scf/krhf.cpp
/// @brief cpu::scf::KRHF — Driver<scf::Phase> over the FFTDF kernel.
///
/// DIIS stays off, so the mix stage is the identity and finite-temperature
/// convergence checks |ΔA| and occupation change.

#include "atomiverse/cpu/scf/krhf.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf.h"
#include "atomiverse/cpu/scf/internal/krhf_fermi.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::scf
{
namespace
{

using internal::KrhfCycleOwner;

KrhfCycleOwner* require_cycle(KrhfCycleOwner* cycle)
{
    if (!cycle || !*cycle)
        throw std::runtime_error("cpu::scf::KRHF: SCF cycle is not open");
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

    Stage(KrhfCycleOwner* cycle, Kind kind) : cycle_(cycle), kind_(kind) {}

    [[nodiscard]] std::string name() const override
    {
        switch (kind_)
        {
        case Kind::Fock:
            return "krhf_fock";
        case Kind::Mix:
            return "krhf_mix";
        case Kind::Diag:
            return "krhf_diagonalize";
        case Kind::Density:
            return "krhf_density";
        case Kind::Check:
            return "krhf_check";
        }
        throw std::logic_error("cpu::scf::KRHF: unknown stage");
    }

    void launch(const cpu::LaunchContext& ctx) override
    {
        if (!ctx.at(phase_of(kind_)) || kind_ == Kind::Mix)
            return;
        auto& cycle = **require_cycle(cycle_);
        if (kind_ == Kind::Fock)
        {
            // KSCF.get_fock with diis=None: F = H + J − ½K, then energy_elec.
            internal::krhf_cycle_fock(cycle);
            return;
        }
        if (kind_ == Kind::Diag)
        {
            internal::krhf_cycle_diagonalize(cycle);
            return;
        }
        if (kind_ == Kind::Density)
        {
            internal::krhf_cycle_density(cycle);
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error("cpu::scf::KRHF: check stage has no ConvergenceMetrics");
        const double ha = internal::krhf_cycle_energy(cycle);
        const double dha = internal::krhf_cycle_delta(cycle);
        ctx.runtime.loop.metrics->residual = internal::krhf_cycle_residual(cycle);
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
        throw std::logic_error("cpu::scf::KRHF: unknown stage");
    }

    KrhfCycleOwner* cycle_ = nullptr;
    Kind kind_ = Kind::Fock;
};

/// @brief Require stable occupations even when the free energy is flat.
class EnergyDelta : public cpu::Criterion
{
  public:
    EnergyDelta(double tol_ha, bool smeared)
        : tol_ev_(tol_ha * units::kHartreeInEv), residual_tol_(smeared ? 1e-10 : 1e-8)
    {
    }

    [[nodiscard]] std::string name() const override { return "krhf_energy_delta"; }

    [[nodiscard]] bool contributes_to_convergence() const override { return true; }

    void launch(const cpu::LaunchContext& /*ctx*/) override {}

    ATV::Verdict verdict(const cpu::LoopState& s) override
    {
        if (s.metrics.energy_change < tol_ev_ && s.metrics.residual < residual_tol_)
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    double tol_ev_ = 0.0;
    double residual_tol_;
};

} // namespace

struct KRHF::Loop
{
    internal::KrhfCycleOwner cycle{nullptr, &internal::krhf_cycle_delete};
    internal::KrhfFilling filling;
    Stage fock;
    Stage mix;
    Stage diag;
    Stage density;
    Stage check;
    EnergyDelta criterion;

    Loop(double tol_ha, bool smeared)
        : fock(&cycle, Stage::Kind::Fock), mix(&cycle, Stage::Kind::Mix), diag(&cycle, Stage::Kind::Diag),
          density(&cycle, Stage::Kind::Density), check(&cycle, Stage::Kind::Check), criterion(tol_ha, smeared)
    {
    }
};

KRHF::KRHF(BasisSet basis_in, int charge_in, double tol_in, int max_iter_in, double sigma_ha_in)
    : basis_(basis_in), charge_(charge_in), tol_(tol_in), max_iter_(max_iter_in), sigma_ha_(sigma_ha_in),
      loop_(std::make_unique<Loop>(tol_, sigma_ha_ > 0))
{
    if (!(tol_ > 0) || !std::isfinite(tol_) || max_iter_ < 1)
        throw std::invalid_argument("KRHF: tol must be finite and > 0, max_iter at least 1");
    internal::require_krhf_width(sigma_ha_);
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->set_serial_on_replica();
    this->build();
}

void KRHF::set_fft_mesh(std::array<int, 3> mesh)
{
    internal::require_full_mesh(k_points_, "KRHF", mesh);
    if (mesh != fft_mesh_)
    {
        fft_mesh_ = mesh;
        invalidate_result();
    }
}

void KRHF::set_k_points(const ATV::electronic::MonkhorstPack& mesh)
{
    internal::require_full_mesh(mesh, "KRHF", fft_mesh_);
    if (mesh != k_points_)
    {
        k_points_ = mesh;
        invalidate_result();
    }
}

void KRHF::invalidate_result()
{
    status_.reset();
    metrics_ = {};
    energy_ha_ = 0;
    iterations_ = 0;
    loop_->filling = {};
}

// NOLINTNEXTLINE(bugprone-exception-escape): destroying a driver while it dispatches has to end the program
KRHF::~KRHF()
{
    if (loop_)
        loop_->cycle.reset();
    // Drop built stages while the heap loop is still alive.
    this->shutdown();
}

// NOLINTNEXTLINE(bugprone-exception-escape): moving a driver bound to a Runtime has to end the program
KRHF::KRHF(KRHF&&) noexcept = default;

const std::vector<std::vector<double>>& KRHF::occupations() const { return loop_->filling.occupations; }

std::optional<double> KRHF::chemical_potential() const { return loop_->filling.mu; }
double KRHF::electron_count() const { return loop_->filling.electrons; }
double KRHF::entropy() const { return loop_->filling.entropy; }

void KRHF::destroy_on(cpu::Runtime& rt)
{
    if (loop_)
        loop_->cycle.reset();
    cpu::Driver<ATV::scf::Phase>::destroy_on(rt);
}

void KRHF::commit(Frame& frame, int executed, int cap, Write write, GradientResult* forces)
{
    if (!this->converged())
    {
        const double last = internal::krhf_cycle_energy(*loop_->cycle);
        throw std::runtime_error("KRHF: SCF did not converge in " + std::to_string(cap) +
                                 " iterations (last |energy| = " + std::to_string(last) + " Ha)");
    }
    if (write == Write::Stress)
        internal::publish_kpoint_stress(frame, *loop_->cycle);
    if (forces)
    {
        *forces = internal::krhf_cycle_forces(*loop_->cycle);
        internal::publish_kpoint_forces(frame, *forces, write == Write::Accumulate);
    }
    energy_ha_ = internal::krhf_cycle_energy(*loop_->cycle);
    loop_->filling = internal::krhf_cycle_filling(*loop_->cycle);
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

void KRHF::solve(Frame& frame, Write write, GradientResult* forces)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        units::evaluate_in(frame, "electronic", [&](Frame& native) { solve(native, write, forces); });
        return;
    }
    this->setup_pass(frame);
    try
    {
        loop_->cycle = internal::krhf_cycle_open(frame, basis_, k_points_, charge_, sigma_ha_, fft_mesh_,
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

ATV::electronic::EnergyResult KRHF::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    solve(scratch, Write::None);
    return {energy_ha_, this->converged(), iterations_};
}

ATV::electronic::EnergyResult KRHF::calc_energy(Frame& frame)
{
    solve(frame, Write::Overwrite);
    return {energy_ha_, this->converged(), iterations_};
}

BigInt KRHF::run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic", [&](Frame& native) {
            Runtime::ScopedFrame binding(*ctx.exec.runtime, native);
            return run_nested_erased(ctx, native, budget);
        });
    }
    if (ctx.exec.forces_requested && !provides_force())
        throw std::invalid_argument("KRHF forces require sigma_ha = 0");
    if (!ctx.exec.runtime)
        throw std::runtime_error("cpu::scf::KRHF: nested run has no Runtime");
    loop_->cycle = internal::krhf_cycle_open(frame, basis_, k_points_, charge_, sigma_ha_, fft_mesh_,
                                             ctx.exec.forces_requested ? internal::KpointDerivative::Forces
                                                                       : internal::KpointDerivative::None);
    const ATV::detail::ScopeExit release([this] { loop_->cycle.reset(); });
    const int cap = budget > 0 ? ATV::detail::iteration_cap(budget) : max_iter_;
    const auto executed = static_cast<int>(cpu::Driver<ATV::scf::Phase>::run_nested(ctx, frame, cap));
    GradientResult result;
    commit(frame, executed, cap, Write::Accumulate, ctx.exec.forces_requested ? &result : nullptr);
    return executed;
}

std::array<double, 6> KRHF::calc_stress(Frame& frame)
{
    if (sigma_ha_ > 0)
        throw std::invalid_argument("KRHF stress requires sigma_ha = 0");
    solve(frame, Write::Stress);
    return internal::kpoint_pressure(frame);
}

GradientResult KRHF::calc_forces(Frame& frame)
{
    if (!provides_force())
        throw std::invalid_argument("KRHF forces require sigma_ha = 0");
    GradientResult result;
    solve(frame, Write::Overwrite, &result);
    return result;
}

} // namespace ATV::cpu::scf
