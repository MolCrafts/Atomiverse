#pragma once
#include "atomiverse/cpu/component/mover.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/montecarlo/internal/bridge_closure.h"
#include <array>
#include <optional>
#include <vector>

namespace ATV::cpu::mc
{
/// @brief Exchange labelled tails of linear homopolymers at matched P-Q cuts.
/// Mark P and Q with atoms.group_mask values 1 and 2, all other beads with 0.
/// Only P and Q move. The Q-R-T bend is flexible.
class InterchainBridgeMove final : public Mover, public NeighborConsumer
{
  public:
    /// @brief Draw a pair of feasible bridges from the half neighbor list.
    /// @param search_radius Positive L-L search radius in run length units.
    /// @param min_exit_angle Minimum Q-R-T angle in radians, in [0, pi).
    explicit InterchainBridgeMove(double search_radius, double min_exit_angle = 0);
    [[nodiscard]] std::string name() const override { return "interchain_bridge"; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override;
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    [[nodiscard]] bool changes_connectivity() const override { return true; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief Radius for finding candidate L pairs.
    /// @return Search radius in run length units.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return radius_; }
    /// @brief Lower bound on the Q-R-T bend.
    /// @return Configured minimum angle in radians.
    [[nodiscard]] double min_exit_angle() const { return min_exit_angle_; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Proposal factors in ascending L tag order.
    struct Proposal
    {
        std::array<TagInt, 2> tags;
        std::array<std::size_t, 2> pairs;                         ///< Forward and reverse eligible pair counts.
        std::array<int, 2> forward, reverse;                      ///< Admissible roots per path.
        std::array<double, 2> old_determinants, new_determinants; ///< Absolute Jacobians [length^6].
        double log_ratio; ///< Proposal and constraint correction before the energy term.
    };
    /// @brief Inspect the last attempt, including rejected proposals.
    /// @return Statistics or an empty optional for a null attempt.
    [[nodiscard]] const std::optional<Proposal>& last_proposal() const { return last_; }

  private:
    struct PathData
    {
        std::array<int, 6> rows{};
        internal::Bridge geometry;
        std::size_t degree = 0;
    };
    void resolve_paths(const Frame& frame);
    std::size_t count_pairs(const LaunchContext& ctx, std::array<int, 2>& chosen,
                            std::optional<std::size_t> forward_count = std::nullopt);
    double radius_, min_exit_angle_, exit_cos_;
    std::vector<TagInt> pivots_;
    std::vector<PathData> paths_;
    std::vector<int> by_left_;
    std::optional<Proposal> last_;
};
} // namespace ATV::cpu::mc
