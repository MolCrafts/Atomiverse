/// @brief Buffered 14-7 van der Waals interactions on reduced sites.
#pragma once

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include <array>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace ATV::cpu
{
/// @brief Halgren buffered 14-7 with cubic-mean diameters and HHG well depths.
class PairBuffered147 final : public PairPotential
{
  public:
    /// @brief Set the complete class table in run units.
    ///
    /// In C++, call `frame.build_special_list()` after adding or changing bonds
    /// and before evaluation. Reduced sites use the first shell to find a sole
    /// parent, and special weights use the bonded shells to scale or exclude pairs.
    /// Python builds the list automatically when importing Frame bonds.
    /// @param coeffs Type ID to minimum diameter [length], depth [energy] and optional reduction in [0,1].
    /// @param cutoff Outer site cutoff [length].
    /// @param bond_bound Maximum length of any reduced bond [length].
    /// @param taper Switch onset [length], default 0.9 times cutoff.
    /// @param special Dimensionless scales for graph distances one through four.
    /// @param overrides Type pairs to whole minimum distance [length] and depth [energy].
    PairBuffered147(const std::map<int, std::vector<double>>& coeffs, double cutoff, double bond_bound,
                    std::optional<double> taper = std::nullopt, std::array<double, 4> special = {0, 0, 1, 1},
                    const std::map<std::pair<int, int>, std::array<double, 2>>& overrides = {});

    /// @brief Read the supplied type parameters.
    /// @return Minimum diameter [length], depth [energy] and optional reduction by type ID.
    [[nodiscard]] const auto& coeffs() const { return coeffs_; }
    /// @brief Read the explicit pair parameters before mixing.
    /// @return Minimum distance [length] and depth [energy] keyed by the supplied type pairs.
    [[nodiscard]] const auto& overrides() const { return overrides_; }
    /// @brief Read the bound used to pad the neighbor list.
    /// @return Maximum reduced bond length in run length units.
    [[nodiscard]] double bond_bound() const { return bound_; }
    /// @brief Read the resolved switch onset.
    /// @return Distance in run length units.
    [[nodiscard]] double taper() const { return onset_; }
    /// @brief Read the bonded-neighbor scaling factors.
    /// @return Dimensionless weights for 1-2 through 1-5 pairs, in order.
    [[nodiscard]] const std::array<double, 4>& special() const { return special_; }
    /// @brief Site cutoff before padding for the neighbor list.
    /// @return Distance in run length units.
    [[nodiscard]] double cutoff() const { return cutoff_; }
    [[nodiscard]] std::string name() const override { return "buffered/14-7"; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    void build(const BuildContext& ctx) override;

  private:
    struct Entry
    {
        double delta, gamma, numerator;
    };
    struct Site
    {
        Vec3 offset, force;
        int parent{}, type{};
        double shift{};
    };
    struct Mark
    {
        int center;
        double scale;
    };
    void compute(const LaunchContext& ctx) override;
    void prepare(const Frame& f);
    void mark_shells(int i, int n, Span<const int> counts, Span<const TagInt> partners, const TagIndex& owners);
    double cutoff_, bound_, onset_;
    std::array<double, 4> special_;
    std::map<int, std::vector<double>> coeffs_;
    std::map<std::pair<int, int>, std::array<double, 2>> overrides_;
    std::map<int, int> classes_;
    std::vector<double> shifts_;
    std::vector<Entry> table_;
    std::vector<Site> sites_;
    std::vector<Mark> marks_;
};
} // namespace ATV::cpu
