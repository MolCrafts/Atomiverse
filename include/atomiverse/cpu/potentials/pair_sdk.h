/// @brief SDK 9-6 pair potential with a hard radial cutoff.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"

namespace ATV::cpu {

/// @brief 6.75 ε [(σ/r)^9 − (σ/r)^6], normalized to minimum −ε before shifting.
class PairSDK final : public PairPotential {
  public:
    /// @brief Uniform coefficients, independent of atom type.
    /// @param epsilon Well depth [energy].
    /// @param sigma Zero crossing [length].
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights.
    PairSDK(double epsilon, double sigma, double cutoff, bool shift = false,
            std::array<double, 3> special = {1, 1, 1});

    /// @brief Symmetric type table with no mixing.
    /// @param coeffs (i,j) to ε [energy], σ [length] and optional
    /// radius [length]. Supply every unordered pair for types 0 through the largest id.
    /// @param cutoff Default radius [length].
    /// @param shift Subtract each pair's cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights.
    PairSDK(const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
            double cutoff, bool shift = false,
            std::array<double, 3> special = {1, 1, 1});

    /// @brief Identify the pair style.
    /// @return LAMMPS style name.
    std::string name() const override { return "lj/spica"; }
    /// @brief Request stable partner identities for typed runs.
    /// @return Required ghost fields.
    std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reset the walk and reserve special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry {
        double rc2, a, b, na, mb, offset;
        md::PairTerm radial(double q, double t, double w) const {
            const double s = t * t;
            return {w * q * s * (na * t - mb), w * (s * (a * t - b) - offset)};
        }
    };
    void compute(const LaunchContext& ctx) override;
    std::vector<Entry> table_;
    std::size_t width_ = 0;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
