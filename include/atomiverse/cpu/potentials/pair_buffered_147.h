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
    /// @param coeffs Type ID to minimum diameter [length], depth [energy] and optional reduction in [0,1].
    /// @param cutoff Outer site cutoff [length].
    /// @param bond_bound Maximum length of any reduced bond [length].
    /// @param taper Switch onset [length], default 0.9 times cutoff.
    /// @param special Dimensionless scales for graph distances one through four.
    /// @param overrides Type pairs to whole minimum distance [length] and depth [energy].
    PairBuffered147(const std::map<int, std::vector<double>>& coeffs, double cutoff, double bond_bound,
                    std::optional<double> taper = std::nullopt, std::array<double, 4> special = {0, 0, 1, 1},
                    const std::map<std::pair<int, int>, std::array<double, 2>>& overrides = {});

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
    std::map<int, int> classes_;
    std::vector<double> shifts_;
    std::vector<Entry> table_;
    std::vector<Site> sites_;
    std::vector<Mark> marks_;
};
} // namespace ATV::cpu
