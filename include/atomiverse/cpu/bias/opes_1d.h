/// @file cpu/bias/opes_1d.h
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::bias
{
class RmsdCV;
namespace internal
{
struct Tuple;
}

/// @brief Fixed-width, uncompressed on-the-fly probability enhanced sampling on a scalar CV.
///
/// Use one instance per live top-level, single-rank Verlet trajectory. Production calls
/// 1 + pace, 1 + 2 pace, ... deposit kernels. Setup and trials only read history.
class OPES1D final : public cpu::Bias
{
  public:
    /// @brief Start an empty density estimate.
    /// @param cv Owned coordinate. Custom gradients refer to whole Cartesian positions.
    /// @param sigma Positive kernel width in CV units.
    /// @param temperature Positive temperature in run units.
    /// @param barrier Positive magnitude of the lower bias bound in run energy units.
    /// @param bias_factor Dimensionless well-tempered factor greater than one.
    /// @param pace Positive number of production calls between deposits.
    OPES1D(std::unique_ptr<CollectiveVariable> cv, double sigma, double temperature, double barrier,
           double bias_factor = 10, BigInt pace = 10);

    /// @brief Identify the bias.
    /// @return Diagnostic name.
    [[nodiscard]] std::string name() const override { return "opes_1d"; }
    /// @brief Resolve the CV and reset the trajectory.
    /// @param ctx Initial Frame and run units.
    void build(const BuildContext& ctx) override;
    /// @brief Evaluate the bias, including any new kernel.
    /// @param ctx Current Frame and force and stress requests.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release ownership while retaining the final results.
    /// @param ctx Ending trajectory.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Inspect the coordinate without transferring ownership.
    /// @return Read-only reference valid for the lifetime of this bias.
    [[nodiscard]] const CollectiveVariable& cv() const noexcept { return *cv_; }
    /// @brief Read the fixed Gaussian width.
    /// @return Standard deviation in CV units.
    [[nodiscard]] double sigma() const noexcept { return sigma_; }
    /// @brief Read the sampling temperature.
    /// @return Temperature in run units.
    [[nodiscard]] double temperature() const noexcept { return temperature_; }
    /// @brief Read the magnitude of the lower bias bound.
    /// @return Positive barrier in run energy units.
    [[nodiscard]] double barrier() const noexcept { return barrier_; }
    /// @brief Read the well-tempered bias factor.
    /// @return Dimensionless factor greater than one.
    [[nodiscard]] double bias_factor() const noexcept { return factor_; }
    /// @brief Read the deposition interval.
    /// @return Number of production calls between deposits.
    [[nodiscard]] BigInt pace() const noexcept { return pace_; }

    /// @brief Read the history length.
    /// @return Number of kernels since the last build.
    [[nodiscard]] std::size_t n_kernels() const { return centers_.size(); }
    /// @brief Inspect the kernel locations.
    /// @return Centers in CV units in deposition order.
    [[nodiscard]] const std::vector<double>& centers() const { return centers_; }
    /// @brief Inspect the importance weights.
    /// @return Dimensionless weights in deposition order.
    [[nodiscard]] std::vector<double> weights() const;
    /// @brief Read the accumulated weight.
    /// @return Sum of dimensionless weights.
    [[nodiscard]] double weight_sum() const { return weight_sum_.high; }
    /// @brief Read the mean density over deposited centers.
    /// @return Z in inverse CV units, zero for empty history.
    [[nodiscard]] double normalization() const;
    /// @brief Read the last coordinate.
    /// @return Value in CV units.
    [[nodiscard]] double last_cv() const { return value_; }
    /// @brief Read the bias contribution.
    /// @return Energy in run units, zero for empty history.
    [[nodiscard]] double last_bias_energy() const { return energy_; }
    /// @brief Read the slope at fixed history.
    /// @return Energy per CV unit, zero for empty history.
    [[nodiscard]] double last_bias_gradient() const { return slope_; }

  private:
    [[nodiscard]] bool requires_md_history() const override { return true; }
    void reserve_history(BigInt launches) override;
    void invalidate_inputs(InputChange change, const BuildContext& ctx) override;
    void update(bool deposit);
    void apply(const LaunchContext& ctx, const internal::Tuple& tuple) const;

    std::unique_ptr<CollectiveVariable> cv_;
    double sigma_, temperature_, barrier_, factor_;
    BigInt pace_;
    const Context* owner_ = nullptr;
    const RmsdCV* rmsd_ = nullptr;
    using Compact = internal::Tuple (*)(const CollectiveVariable&, const Frame&, bool);
    Compact compact_ = nullptr;
    std::vector<double> gradient_;
    double thermal_ = 0, amplitude_ = 0;
    BigInt step_ = 0;
    std::vector<double> centers_, log_weights_;
    ATV::path::internal::CompensatedSum weight_sum_{}, quadrature_{};
    double value_ = 0, energy_ = 0, slope_ = 0;
};
} // namespace ATV::cpu::bias
