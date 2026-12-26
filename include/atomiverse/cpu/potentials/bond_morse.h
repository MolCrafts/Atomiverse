#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu {

/// @brief Unshifted Morse bonds, U = D0 (1 - exp(-alpha (r - r0)))².
/// Each zero-based Frame bond type selects one row. Coincident endpoints
/// retain U(0) and exert zero force.
class BondMorse final : public Bond {
  public:
    /// @brief Supply equally sized, nonempty tables of finite positive values.
    /// @param D0 Dissociation energies [run energy].
    /// @param alpha Inverse widths [1/run length].
    /// @param r0 Equilibrium lengths [run length].
    BondMorse(std::vector<double> D0, std::vector<double> alpha,
              std::vector<double> r0);

    /// @brief Identify this component.
    /// @return The profiling label.
    std::string name() const override { return "morse_bond"; }

    /// @brief Reserve tuple and force storage.
    /// @param ctx Driver setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Release the resolved topology.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct Coeff {
        double depth, alpha, r0, prefactor;
    };
    std::vector<Coeff> coeffs_;
    md::DropTally drops_;
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
