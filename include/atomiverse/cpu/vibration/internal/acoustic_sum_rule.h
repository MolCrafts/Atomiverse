#pragma once

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

namespace ATV::cpu::vib::internal
{
/// Project out uniform Cartesian translations before mass weighting.
class AcousticSumRule final : public cpu::Component
{
  public:
    explicit AcousticSumRule(HessianWorkspace* ws) : ws_(ws) {}
    [[nodiscard]] std::string name() const override { return "phonon_acoustic_sum_rule"; }
    void launch(const cpu::LaunchContext& ctx) override;

    /// Symmetric 3N by 3N Cartesian matrix, with space for 9N row means.
    static void project(xt::xtensor<double, 2>& h, double* means);

  private:
    HessianWorkspace* ws_;
};
} // namespace ATV::cpu::vib::internal
