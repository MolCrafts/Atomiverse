/// @file cpu/potentials/three_body_table.h
/// @brief Nearest-sample three-body interactions.
#pragma once

#include <array>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{
/// @brief Tabulated triplet forces and energy (Scherer et al., JCTC 16, 3194, 2020).
///
/// Each owned centre visits each unordered pair of image neighbours once.
/// The lower tag selects the first neighbour label. The shorter leg selects
/// the first radial coordinate independently of that label order.
class ThreeBodyTable : public Potential, public NeighborConsumer
{
  public:
    /// @brief Six force coefficients [energy/length²] in row order, then U [energy].
    using Sample = std::array<double, 7>;
    /// @brief Leg cutoff, radial count, first and last radius, and angle-fast samples.
    using Grid = std::tuple<double, int, double, double, std::vector<Sample>>;
    /// @brief Tables indexed by centre, first neighbour and second neighbour labels.
    using Tables = std::map<std::tuple<std::string, std::string, std::string>, Grid>;

    /// @brief Install a complete set of ordered triplets in run units.
    /// @param mapping Frame type indices to labels. Multiple indices may share a label.
    /// @param tables For N radial knots, supply 2N angular midpoints per radial pair,
    /// upper triangle including diagonal for like neighbours and full square otherwise.
    /// Lengths use run length units. The I,J,J cutoff admits a J leg at I.
    ThreeBodyTable(const std::map<int, std::string>& mapping, Tables tables);

    [[nodiscard]] std::string name() const override { return "three_body_table"; }
    /// @brief Maximum supplied cutoff.
    /// @return Required neighbour coverage [length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    class Walk;
    struct Section
    {
        double cut_sq = 0, lower = 0, upper = 0, step = 0;
        std::size_t n = 0;
        std::vector<Sample> rows;
        struct AngleEdge
        {
            double cosine;
            std::size_t upper_bin;
        };
        std::vector<AngleEdge> edges;
        [[nodiscard]] std::size_t bin(double radius) const;
        [[nodiscard]] std::size_t angle_bin(double cosine) const;
    };

    std::map<int, std::size_t> index_;
    std::vector<Section> sections_;
    std::size_t width_;
    double cutoff_ = 0;
    bool common_grid_ = true;
};
} // namespace ATV::cpu
