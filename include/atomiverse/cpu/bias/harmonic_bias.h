/// @file cpu/bias/harmonic_bias.h
/// @brief HarmonicBias — U = ½ k (ξ−ξ0)², F = −k(ξ−ξ0) ∇ξ.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{

class RmsdCV;

/// @brief Harmonic restraint. Built-in distance, angle, dihedral and RMSD CVs also
/// contribute the requested virial. Torsion differences are direct by default.
class HarmonicBias : public cpu::Bias
{
  public:
    /// @param cv Owned collective variable.
    /// @param k Force constant [run energy / CV-unit²].
    /// @param center Bias centre ξ0 [CV unit].
    /// @param periodic For DihedralCV only, use the nearest displacement in (−π, π] radians.
    HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k, double center, bool periodic = false);

    /// @brief Whether the bias wraps torsion differences. The measured CV stays signed.
    [[nodiscard]] bool periodic() const { return periodic_; }
    [[nodiscard]] std::string name() const override { return "harmonic_bias"; }
    /* role via Potential/kind base */

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] double last_cv() const { return last_cv_; }
    [[nodiscard]] double last_bias_energy() const { return last_u_; }

  private:
    std::unique_ptr<CollectiveVariable> cv_;
    double k_;
    double center_;
    bool periodic_;
    std::vector<double> grad_;
    template <class CV>
    void launch_impl(const LaunchContext& ctx);
    using Compact = void (HarmonicBias::*)(const LaunchContext&);
    Compact compact_ = nullptr;
    const RmsdCV* rmsd_ = nullptr;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*ctx*/) override;
    double last_cv_ = 0.0;
    double last_u_ = 0.0;
};

} // namespace ATV::cpu::bias
