#pragma once
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include <array>
#include <vector>

namespace ATV::cpu
{
/// @brief Screened nuclear repulsion using atoms.atomic_number (1–118).
class PairZBL final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Switch ZBL smoothly to zero in physical or referenced units.
    /// @param inner Positive switch onset [run length].
    /// @param outer Cutoff greater than inner [run length].
    PairZBL(double inner, double outer);
    /// @brief Identify the style.
    /// @return Unit style name.
    [[nodiscard]] std::string name() const override { return "zbl"; }
    /// @brief Request stable nuclear identities.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Prepare screening and switch coefficients.
    /// @param ctx Runtime units and workspace.
    void build(const BuildContext& ctx) override;

    /// @brief Expose the switching endpoint.
    /// @return Outer radius [run length].
    [[nodiscard]] AccReal pair_cutoff() const { return cutoff_; }
    /// @brief Require coverage through the switch.
    /// @return Neighbor radius [run length].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    /// @brief Advertise the half-list requirement.
    /// @return This consumer.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief Place nuclear forces on the pair level.
    /// @return Pair term for rRESPA.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }
    /// @brief Accumulate energy, force and virial contributions.
    /// @param ctx Current frame and neighbor list.
    void launch(const LaunchContext& ctx) override;

  private:
    struct alignas(64) Interval
    {
        std::array<double, 8> energy;
    };
    std::vector<Interval> intervals_;
    struct Entry
    {
        double scale{}, inverse_length{}, a{}, b{}, c{};
        int offset = -1;
    };
    void tabulate(Entry& e);
    static constexpr int stride = 119;
    double inner_, cutoff_;
    std::vector<Entry> table_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
