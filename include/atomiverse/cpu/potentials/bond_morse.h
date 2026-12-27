#pragma once

#include "atomiverse/core/internal/bond_morse.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

namespace ATV::python {
struct BondMorseBinding;
}

namespace ATV::cpu {

/// @brief Unshifted Morse bonds, U = D0 (1 - exp(-alpha (r - r0)))².
/// Each zero-based Frame bond type selects one row. Coincident endpoints
/// retain U(0) and exert zero force.
class BondMorse final : public Potential {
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

    /// @brief Account for this term in the bond energy.
    /// @return The bond profiling category.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }

    /// @brief Schedule this term at the bonded rRESPA level.
    /// @return The bond term.
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::bond;
    }

    /// @brief The energy depends only on bond geometry for fixed coefficients.
    /// @return True for trial evaluations.
    bool trial_invariant() const override { return true; }

    /// @brief Reserve tuple and force storage.
    /// @param ctx Driver setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate the requested Morse bond forces, energy and virial.
    /// @param ctx Driver evaluation context.
    /// @throws std::runtime_error If an owned row's bond count is outside
    /// [0, kBondPerAtom] when rebuilding the topology. All counts are checked
    /// before reading tuples or changing the cache.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release the resolved topology.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    friend struct ATV::python::BondMorseBinding;
    std::vector<ATV::internal::BondMorseCoeff> coeffs_;
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
