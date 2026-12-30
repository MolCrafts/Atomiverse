#pragma once

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/criterion.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/scf/internal/gks.h"

namespace ATV::cpu::scf::internal
{
class GksStage : public cpu::Component
{
  public:
    GksStage(const std::unique_ptr<GksCycle>& cycle, const char* label, void (GksCycle::*operation)() = nullptr)
        : cycle_(cycle), label_(label), operation_(operation)
    {
    }
    [[nodiscard]] std::string name() const override { return label_; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (!cycle_)
        {
            throw std::logic_error("GKS: missing SCF workspace");
        }
        if (operation_)
        {
            ((*cycle_).*operation_)();
            return;
        }
        auto& metrics = *ctx.runtime.loop.metrics;
        metrics.energy = cycle_->result().energy * units::kHartreeInEv;
        metrics.energy_change = cycle_->delta() * units::kHartreeInEv;
        metrics.residual = cycle_->gradient();
    }

  private:
    const std::unique_ptr<GksCycle>& cycle_;
    const char* label_;
    void (GksCycle::*operation_)();
};

class SpinorConverged : public cpu::Criterion
{
  public:
    explicit SpinorConverged(double tol) : threshold_(tol * units::kHartreeInEv) {}
    [[nodiscard]] std::string name() const override { return "gks_converged"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    void launch(const cpu::LaunchContext& /*ctx*/) override {}
    Verdict verdict(const cpu::LoopState& state) override
    {
        return state.metrics.energy_change < threshold_ && state.metrics.residual < 1e-8 ? Verdict::Converged
                                                                                         : Verdict::Continue;
    }

  private:
    double threshold_;
};
} // namespace ATV::cpu::scf::internal
