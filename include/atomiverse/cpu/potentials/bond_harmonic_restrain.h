#pragma once

#include "atomiverse/cpu/potentials/bond.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ATV::cpu
{
/// @brief Harmonic restraint K(r − r₀)² with a distinct initial length for each bond.
///
/// The first successful build records Cartesian coordinates by atom tag.
/// Both distances use the current cell's minimum image. Reuse the evaluator
/// across runs to keep the reference. At coincidence the force is zero.
class BondHarmonicRestrain final : public Bond
{
  public:
    /// @brief Set the stiffness table indexed by raw bond type.
    /// @param K Finite coefficients [energy/length²] including the half factor.
    /// @throws std::invalid_argument for an empty or nonfinite table.
    explicit BondHarmonicRestrain(std::vector<double> K);

    /// @brief Read the stiffness table.
    /// @return Coefficients [energy/length²] in run units.
    [[nodiscard]] const std::vector<double>& K() const { return k_; }

    /// @brief Identify the evaluator.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "harmonic_restrain_bond"; }
    /// @brief Require all reference atoms on one rank.
    /// @return True because the snapshot is local.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Resolve atom identities at setup.
    /// @return True to request the Frame tag index.
    [[nodiscard]] bool requires_tag_index() const override { return true; }

    /// @brief Validate the topology and capture or rebind the reference.
    /// @param ctx Frame and runtime at setup.
    void build(const BuildContext& ctx) override;
    /// @brief Invalidate derived tuples while preserving the snapshot.
    /// @param ctx Frame and runtime at teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    std::vector<double> k_;
    std::optional<std::string_view> units_;
    std::optional<units::ReducedReference> scales_;
    std::vector<std::array<double, 3>> reference_;
    TagIndex index_;
    TagInt first_tag_{};

    md::BondedTupleCache cache_;
    std::vector<int> rows_;
    std::vector<double> lengths_;
    std::uint64_t box_revision_{};

    void capture(const Frame& frame);
    void resolve(const LaunchContext& ctx);
    void update_lengths(const Frame& frame);
    void compute(const LaunchContext& ctx) override;
};
} // namespace ATV::cpu
