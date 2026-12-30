#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/internal/fene_expand.h"
#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

namespace ATV::python
{
struct FeneExpandBinding;
}

namespace ATV::cpu
{

/// @brief FENE spring and repulsive LJ core at signed separation r - delta.
/// Uses the run's units and zero-based bond types. For q = 1 - ((r-delta)/R0)^2
/// below 0.1, warn and use 0.1 for energy and force. Reject |r-delta| >= 2 R0,
/// coincident atoms and zero shifted separation.
class BondFeneExpand final : public Bond
{
  public:
    /// @brief FENE with a bonded WCA core and zero radial offset per type.
    /// @param K Positive stiffness [energy/length²].
    /// @param R0 Positive extension scale [length].
    /// @param epsilon Nonnegative core energy [energy].
    /// @param sigma Positive LJ diameter [length].
    BondFeneExpand(const std::vector<double>& K, const std::vector<double>& R0, const std::vector<double>& epsilon,
                   const std::vector<double>& sigma);

    /// @brief Supply one coefficient of each kind per bond type.
    /// @param K Positive stiffness [energy/length²].
    /// @param R0 Positive extension scale [length].
    /// @param epsilon Nonnegative core energy [energy].
    /// @param sigma Positive LJ diameter [length].
    /// @param delta Signed radial offset [length].
    BondFeneExpand(const std::vector<double>& K, const std::vector<double>& R0, const std::vector<double>& epsilon,
                   const std::vector<double>& sigma, const std::vector<double>& delta);

    /// @brief Component identifier.
    /// @return The expanded FENE style name.
    [[nodiscard]] std::string name() const override { return "fene_expand_bond"; }

    /// @brief Reserve tuple and force storage.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved topology.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    friend struct ATV::python::FeneExpandBinding;
    std::vector<ATV::internal::FeneExpandCoeff> coeffs_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
