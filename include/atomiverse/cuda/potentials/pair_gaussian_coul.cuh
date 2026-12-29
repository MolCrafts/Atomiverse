/// @file cuda/potentials/pair_gaussian_coul.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>
#include <vector>

namespace ATV::cuda
{

/// @brief Fixed Gaussian and point charges with a hard real-space cutoff.
class PairGaussianCoul : public Pair
{
  public:
    /// @brief Construct the single-device Gaussian Coulomb potential.
    /// @param cutoff Strict interaction radius [Å].
    /// @param eta_by_type Finite inverse widths [Å⁻¹] by atom type. Nonpositive
    /// entries denote points. An empty table denotes all points.
    /// @param include_self Add each owned Gaussian's self energy once.
    PairGaussianCoul(double cutoff, std::vector<double> eta_by_type, bool include_self = true);
    ~PairGaussianCoul() override;
    PairGaussianCoul(const PairGaussianCoul&) = delete;
    PairGaussianCoul& operator=(const PairGaussianCoul&) = delete;
    PairGaussianCoul(PairGaussianCoul&&) noexcept;
    PairGaussianCoul& operator=(PairGaussianCoul&&) noexcept;

    /// @return Whether Gaussian self energy is included.
    [[nodiscard]] bool include_self() const { return include_self_; }
    /// @return Inverse widths [Å⁻¹] indexed by atom type.
    [[nodiscard]] const std::vector<double>& eta_by_type() const { return eta_by_type_; }

    [[nodiscard]] std::string name() const override { return "gaussian/coul"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    std::vector<double> eta_by_type_;
    bool include_self_;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
