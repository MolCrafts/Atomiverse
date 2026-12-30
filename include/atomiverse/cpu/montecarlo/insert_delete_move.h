/// @file cpu/montecarlo/insert_delete_move.h
/// @brief cpu::mc::InsertDeleteMove — grand-canonical insertion/deletion
///        Mover (one exchange species).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/mover.h"

namespace ATV::cpu::mc
{

/// @brief Monte Carlo trial move for μVT: with equal probability, either
///        **insert** one atom at a uniform position in the cell or **delete**
///        one uniformly chosen guest (Frenkel & Smit §5.6.1).
///
/// Insertion appends a fully zeroed row at `nlocal` (velocity, force, charge,
/// image — rows past `nlocal` may hold stale content from
/// earlier deletions), stamps the configured identity and mass — the
/// force-field type into `kAtom_type` and the species Z into
/// `kAtom_atomic_number`, each only when the Frame carries that column — and takes its tag from
/// `Frame::acquire_tag()`, since a tag derived from the row could duplicate a survivor's tag after a
/// deletion. Deletion snapshots the victim and the end row into the Frame patch (full rows, topology
/// included), then `copy_row(victim, nlocal-1)`, `--nlocal`. The end row is snapshotted because it
/// becomes a ghost slot that the trial's halo rebuild overwrites.
/// A deletion drawn with no guests stamps an empty (`Verb::None`) proposal, which the policy
/// rejects.
///
/// A `Mover`. Bound to `sampling::Phase::propose`.
class InsertDeleteMove : public cpu::Mover
{
  public:
    /// @brief Exchange one neutral species in an unbonded Frame.
    /// @param type Force-field type stamped on inserted atoms (must be > 0;
    ///        written when the Frame carries `kAtom_type`).
    /// @param atomic_number Species Z stamped on inserted atoms (0..118, 0 =
    ///        no element; written when the Frame carries
    ///        `kAtom_atomic_number`).
    /// @param mass Mass in the run unit system stamped on inserted atoms (must be > 0;
    ///        use the same species mass the `GcmcMetropolis` Λ was built
    ///        from).
    /// @param allow_hosts Keep rows differing in any present identity column as hosts.
    ///        By default every row must match the guest. Guest mass and charge are always checked.
    /// @throws std::invalid_argument on a non-positive type or mass, or Z
    ///         outside 0..118.
    InsertDeleteMove(int type, int atomic_number, double mass, bool allow_hosts = false);

    /// @brief Inspect the host policy.
    /// @return True if atoms of other identities may remain as hosts.
    [[nodiscard]] bool allow_hosts() const noexcept { return allow_hosts_; }

    /// @brief Report the population change possible with this mover.
    /// @return True for both pure and mixed systems.
    [[nodiscard]] bool changes_population() const override { return true; }

    /// @brief Component identifier.
    /// @return "insert_delete".
    [[nodiscard]] std::string name() const override { return "insert_delete"; }

    /// @brief Reserve the victim and compaction survivor in the rollback patch.
    /// @param ctx Build context containing the MC transaction.
    void build(const cpu::BuildContext& ctx) override;

    /// @brief Default binding: the `propose` phase, order 0.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::sampling::Phase::propose, 0)};
    }

    /// @brief Propose one insertion or deletion (nothing on the bootstrap
    ///        pass).
    /// @param ctx Launch context; reads `runtime.mc.rng`, writes the frame
    ///        and `runtime.mc.proposal`.
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    int type_;          ///< Force-field type stamped on inserted atoms.
    int atomic_number_; ///< Species Z stamped on inserted atoms.
    double mass_;       ///< Mass in the run unit system stamped on inserted atoms.
    bool allow_hosts_;
};

} // namespace ATV::cpu::mc
