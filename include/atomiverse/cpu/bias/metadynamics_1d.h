/// @file cpu/bias/metadynamics_1d.h
/// @brief Well-tempered 1D metadynamics Bias (CPU).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{

class RmsdCV;

namespace internal
{
struct Tuple;
}

/// @brief History-dependent bias \(V(s)=\sum_k h_k e^{-(s-s_k)^2/2\sigma^2}\).
///
/// Well-tempered height: \(h_k = h_0 \exp(-V(s_k)/((γ-1)k_B T))\).
/// Deposit on production calls 1 + pace, 1 + 2 pace, ... . Setup and trials only read history.
class Metadynamics1D : public cpu::Bias
{
  public:
    /// @brief Bias a single CV in top-level, single-rank MD only.
    /// @param cv Owned collective variable.
    /// @param height Initial hill height h0 [run energy units].
    /// @param sigma Hill width [CV unit]. For RMSD use whole tagged coordinates and a run length unit of Å.
    /// @param temperature T [K] for well-tempered factor.
    /// @param bias_factor γ ≥ 1 (well-tempered; γ=1 → non-WT constant height).
    /// @param pace Deposit one hill every this many launches (≥ 1).
    /// @param periodic For DihedralCV only, use the nearest displacement in (−π, π] radians.
    Metadynamics1D(std::unique_ptr<CollectiveVariable> cv, double height, double sigma, double temperature,
                   double bias_factor = 10.0, int pace = 10, bool periodic = false);

    /// @brief Whether the bias wraps torsion differences. The measured CV stays signed.
    [[nodiscard]] bool periodic() const { return periodic_; }
    [[nodiscard]] std::string name() const override { return "metadynamics_1d"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @return Number of hills since the last build.
    [[nodiscard]] std::size_t n_hills() const { return hills_.size(); }
    /// @return Most recent coordinate in CV units.
    [[nodiscard]] double last_cv() const { return last_cv_; }
    /// @return Bias including any new hill in run energy units.
    [[nodiscard]] double last_bias_energy() const { return last_u_; }

  private:
    using Compact = internal::Tuple (*)(const CollectiveVariable&, const Frame&, bool);
    const RmsdCV* rmsd_ = nullptr;
    Compact compact_ = nullptr;
    [[nodiscard]] bool requires_md_history() const override { return true; }
    void reserve_history(BigInt launches) override;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*ctx*/) override;

    std::unique_ptr<CollectiveVariable> cv_;
    double h0_ = 0;
    double sigma_ = 0;
    double temperature_ = 300;
    double gamma_ = 10;
    int pace_ = 10;
    bool periodic_;
    BigInt step_ = 0;
    struct Hill
    {
        double center, height;
    };
    std::vector<Hill> hills_;
    std::vector<double> grad_;
    double last_cv_ = 0;
    double last_u_ = 0;
};

} // namespace ATV::cpu::bias
