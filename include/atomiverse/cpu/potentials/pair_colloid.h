/// @brief Integrated Lennard-Jones interactions of solid spheres and points.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{
/// @brief Everaers–Ejtehadi colloids with explicit pair diameters and center cutoffs.
class PairColloid final : public PairPotential
{
  public:
    /// @brief Hamaker energy, microscopic length, two diameters (zero for a point)
    /// and optional center cutoff in run units.
    struct Coefficient
    {
        double hamaker, sigma, diameter_i, diameter_j;
        std::optional<double> cutoff;

        /// @brief Set the two site sizes explicitly, including point particles.
        /// @param energy Hamaker constant [energy].
        /// @param length Microscopic Lennard-Jones sigma [length].
        /// @param first Diameter of the first type [length].
        /// @param second Diameter of the second type [length].
        /// @param radius Optional center cutoff [length].
        Coefficient(double energy, double length, double first, double second,
                    std::optional<double> radius = std::nullopt)
            : hamaker(energy), sigma(length), diameter_i(first), diameter_j(second), cutoff(radius)
        {
        }
    };

    /// @brief Supply one row per unordered pair of contiguous zero-based types.
    /// @param coeffs Pair coefficients in run units. Like diameters must match.
    /// @param cutoff Default center distance [length], strictly above contact.
    /// @param shift Subtract each pair's energy at its own cutoff.
    /// @param special Dimensionless 1-2, 1-3 and 1-4 weights in [0,1].
    PairColloid(const std::map<std::pair<int, int>, Coefficient>& coeffs, double cutoff, bool shift = false,
                std::array<double, 3> special = {1, 1, 1});

    /// @brief Identify this pair style.
    /// @return Style name.
    [[nodiscard]] std::string name() const override { return "colloid"; }
    /// @brief Request stable force-field types for ghost partners.
    /// @return Ghost fields read during the walk.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Reserve special-bond rows and reset the walk.
    /// @param ctx Current frame and runtime services.
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double cutoff_sq, contact_sq = 0, hamaker, sigma_sq;
        double offset = 0;
        double mixed_scale = 0, sigma6 = 0;
        double h = 0, m = 0, difference_sq = 0, repulsion = 0;
        std::array<double, 9> polynomial{};
        Entry(const Coefficient& coeff, double radius, bool shift);
        [[nodiscard]] md::PairTerm radial(double q) const;
    };
    void compute(const LaunchContext& ctx) override;
    std::size_t width_ = 0;
    std::vector<Entry> table_;
    std::array<double, 3> weights_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
