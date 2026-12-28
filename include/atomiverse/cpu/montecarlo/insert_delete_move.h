/// @file cpu/montecarlo/insert_delete_move.h
/// @brief cpu::mc::InsertDeleteMove — grand-canonical insertion/deletion
///        Mover (single species).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/mover.h"

namespace ATV
{
namespace cpu
{
namespace mc
{

/// @brief Monte Carlo trial move for μVT: with equal probability, either
///        **insert** one atom at a uniform position in the cell or **delete**
///        one uniformly chosen atom (Frenkel & Smit §5.6.1, single species).
///
/// Insertion appends a fully zeroed row at `nlocal` (velocity, force, charge,
/// image, topology counts — rows past `nlocal` may hold stale content from
/// earlier deletions), stamps the configured identity and mass — the
/// force-field type into `kAtom_type` and the species Z into
/// `kAtom_atomic_number`, each only when the Frame carries that column (a
/// coarse-grained frame has no species) — and takes its tag
/// from `Frame::acquire_tag()` — never from identity seeding, which would
/// duplicate a survivor's tag after a delete-compaction. Deletion is the
/// migration compaction primitive: snapshot the victim and the end row into
/// the Frame patch (full rows, topology included), `copy_row(victim,
/// nlocal-1)`, `--nlocal`. The end row must be snapshotted because it becomes
/// a ghost slot that the trial's halo rebuild overwrites.
///
/// A deletion drawn on an empty frame stamps an empty (`Verb::None`)
/// proposal, which the policy rejects — the standard "trial deletion from
/// N = 0 is simply rejected".
///
/// Role `Mover`, capabilities `None`. Bound to `sampling::Phase::propose`.
class InsertDeleteMove : public cpu::Mover
{
  public:
    /// @param type Force-field type stamped on inserted atoms (must be > 0;
    ///        written when the Frame carries `kAtom_type`).
    /// @param atomic_number Species Z stamped on inserted atoms (0..118, 0 =
    ///        no element; written when the Frame carries
    ///        `kAtom_atomic_number`).
    /// @param mass Mass in the run unit system stamped on inserted atoms (must be > 0;
    ///        use the same species mass the `GcmcMetropolis` Λ was built
    ///        from).
    /// @throws std::invalid_argument on a non-positive type or mass, or Z
    ///         outside 0..118.
    InsertDeleteMove(int type, int atomic_number, double mass);

    /// @brief Component identifier.
    /// @return "insert_delete".
    std::string name() const override { return "insert_delete"; }

    /// @brief Structural role.
    /// @return `ComponentRole::Mover`.
    /* role via Mover base */

    /// @brief Default binding: the `propose` phase, order 0.
    std::vector<DefaultBinding> default_bindings() const override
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
};

} // namespace mc
} // namespace cpu
} // namespace ATV
