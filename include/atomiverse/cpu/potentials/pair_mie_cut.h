/// @brief Normalized Mie pair potential with a hard radial cutoff.
#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"
#include "atomiverse/cpu/potentials/pair.h"
#include "atomiverse/potentials/internal/mie_cut.h"

namespace ATV::cpu {

/// @brief C ε [(σ/r)^n − (σ/r)^m], normalized to minimum −ε before shifting.
class PairMieCut final : public PairPotential {
  public:
    /// @brief Uniform coefficients, independent of atom type.
    /// @param epsilon Well depth [energy].
    /// @param sigma Zero crossing [length].
    /// @param n Repulsive exponent, greater than m.
    /// @param m Positive attractive exponent.
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights.
    PairMieCut(double epsilon, double sigma, double n, double m, double cutoff,
               bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Symmetric type table with explicit overrides.
    /// @param coeffs (i,j) to ε [energy], σ [length], n, m and optional
    /// radius [length]. Supply diagonals for types 0 through the largest id.
    /// @param cutoff Default radius [length].
    /// @param mix geometric, arithmetic or sixthpower (LAMMPS conventions).
    /// @param shift Subtract each pair's cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights.
    PairMieCut(const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
               double cutoff, const std::string& mix = "geometric",
               bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Identify the pair style.
    /// @return LAMMPS style name.
    std::string name() const override { return "mie/cut"; }
    /// @brief Request stable partner identities for typed runs.
    /// @return Required ghost fields.
    std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reset the walk and reserve special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

    /// @brief Read the resolved coefficients for backend registration.
    /// @return Immutable table owned by this evaluator.
    const potentials::internal::MieCutTable& coefficients() const {
        return table_;
    }

  private:
    void compute(const LaunchContext& ctx) override;
    potentials::internal::MieCutTable table_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
