/// @file cpu/potentials/bond_harmonic.h
/// @brief BondHarmonic — V = K(r − r₀)² (CPU).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu
{

/// @brief Harmonic bond stretching: V = K(r − r₀)².
///
/// On each topology rebuild, evaluation throws `std::runtime_error` if an
/// owned atom's `num_bond` is outside the inclusive range [0, `bond_per_atom`].
/// Each raw bond type indexes a coefficient row in the K and r0 tables.
class BondHarmonic : public Bond
{
  public:
    /// @brief Index both tables directly by bond type. Pad entry 0 for one-based types.
    /// @param K Force constants [energy/length²] in run units.
    /// @param r0 Equilibrium distances [length] in run units.
    /// @throws std::invalid_argument on unequal lengths at construction or
    ///         on a type outside [0, K.size()) during evaluation.
    BondHarmonic(std::vector<double> K, std::vector<double> r0);

    [[nodiscard]] std::string name() const override { return "harmonic_bond"; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    friend class ATV::cpu::internal::BondedTypes;
    friend class BondNanotubeStretch;
    std::vector<double> K_, r0_;

    /// @brief Resolved-tuple cache; rebuilt on migration / halo full rebuild.
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
