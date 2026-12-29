/// @brief SDK 9-6 pair potential with a hard radial cutoff.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{

/// @brief 6.75 ε [(σ/r)^9 − (σ/r)^6], normalized to minimum −ε before shifting.
class PairSDK final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Uniform coefficients, independent of atom type.
    /// @param epsilon Well depth [energy].
    /// @param sigma Zero crossing [length].
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairSDK(double epsilon, double sigma, double cutoff, bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief Symmetric type table with no mixing.
    /// @param coeffs (i,j) to ε [energy], σ [length] and optional
    /// radius [length]. Supply every unordered pair for types 0 through the largest id.
    /// @param cutoff Default radius [length].
    /// @param shift Subtract each pair's cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairSDK(const std::map<std::pair<int, int>, std::vector<double>>& coeffs, double cutoff, bool shift = false,
            std::array<double, 3> special = {1, 1, 1});

    /// @brief Identify the pair style.
    /// @return Unit style name.
    [[nodiscard]] std::string name() const override { return "lj/spica"; }
    /// @brief Largest interaction radius across all tables.
    /// @return Exclusive cutoff [length].
    [[nodiscard]] AccReal pair_cutoff() const { return cutoff_; }

    /// @brief Declare the required pair list coverage.
    /// @return Maximum interaction radius [length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }

    /// @brief Expose this consumer to the neighbor provider.
    /// @return This object's neighbor contract.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }

    /// @brief Assign this interaction to the pair level of rRESPA.
    /// @return Pair force term.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }

    /// @brief Request stable partner identities for typed runs.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reset the walk and reserve special-bond storage.
    /// @param ctx Frame and runtime services.
    void build(const BuildContext& ctx) override;

    /// @brief Add SDK energy and the requested forces and virial.
    /// @param ctx Current frame and neighbor list.
    void launch(const LaunchContext& ctx) override;

  private:
    struct Entry
    {
        double rc2, a, b, na, mb, offset;
        [[nodiscard]] md::PairTerm radial(double q, double t, double w) const
        {
            const double s = t * t;
            return {w * q * s * (na * t - mb), w * (s * (a * t - b) - offset)};
        }
    };
    AccReal cutoff_ = 0;
    std::vector<Entry> table_;
    std::size_t width_ = 0;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
