/// @brief SDK pair potential with a hard radial cutoff.
#pragma once

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/internal/sdk_form.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{

/// @brief C ε [(σ/r)^n − (σ/r)^m], normalized to minimum −ε before shifting.
class PairSDK final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Uniform 9–6 coefficients, independent of atom type.
    /// @param epsilon Well depth [energy].
    /// @param sigma Zero crossing [length].
    /// @param cutoff Interaction radius [length].
    /// @param shift Subtract the cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairSDK(double epsilon, double sigma, double cutoff, bool shift = false, std::array<double, 3> special = {1, 1, 1});

    /// @brief One SDK well in run units, with an optional pair-specific cutoff.
    struct Coefficient
    {
        std::string label;
        double epsilon, sigma;
        std::optional<double> cutoff;

        /// @brief Specify a 9–6 well.
        /// @param depth Well depth [energy].
        /// @param length Zero crossing [length].
        Coefficient(double depth, double length) : Coefficient("lj9_6", depth, length) {}

        /// @brief Specify a 9–6 well with its own cutoff.
        /// @param depth Well depth [energy].
        /// @param length Zero crossing [length].
        /// @param radius Override for the cutoff [length].
        Coefficient(double depth, double length, double radius) : Coefficient("lj9_6", depth, length, radius) {}

        /// @brief Choose the powers explicitly.
        /// @param form One of lj9_6, lj12_4, lj12_5 or lj12_6.
        /// @param depth Well depth [energy].
        /// @param length Zero crossing [length].
        /// @param radius Override for the cutoff [length].
        Coefficient(std::string form, double depth, double length, std::optional<double> radius = std::nullopt)
            : label(std::move(form)), epsilon(depth), sigma(length), cutoff(radius)
        {
        }
    };

    /// @brief Symmetric type table with no mixing.
    /// @param coeffs (i,j) to optional label, ε [energy], σ [length] and optional
    /// radius [length]. Supply every unordered pair for types 0 through the largest id.
    /// @param cutoff Default radius [length].
    /// @param shift Subtract each pair's cutoff energy.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairSDK(const std::map<std::pair<int, int>, Coefficient>& coeffs, double cutoff, bool shift = false,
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
        internal::SDKPower power;
        [[nodiscard]] md::PairTerm radial(double q, double w) const
        {
            // q = r^-2. Factor out R = r^-m and reuse D = r^-(n-m)
            // in both the potential and -U'(r)/r.
            using Power = internal::SDKPower;
            const double q2 = q * q;
            double r = q2 * q;
            double d = r;
            if (power == Power::lj96)
            {
                d = q * std::sqrt(q);
                r = d * d;
            }
            else if (power == Power::lj124)
            {
                r = q2;
                d = q2 * q2;
            }
            else if (power == Power::lj125)
            {
                r = q2 * std::sqrt(q);
                d = r * q;
            }
            return {w * q * r * (na * d - mb), w * (r * (a * d - b) - offset)};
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
