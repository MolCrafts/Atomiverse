/// @file cpu/component/constraint_protocol.h
/// @brief ConstraintProvider — opt-in protocol for components that remove degrees
///        of freedom. CUDA-free header.
///
/// Follows the `NeighborConsumer` precedent: `Component`
/// stays minimal, and a component that participates inherits the protocol and
/// overrides the matching `as_*` accessor. The driver probes the typed accessor —
/// no `dynamic_cast`, no `name()` matching.
#pragma once

#include "atomiverse/core/precision.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu
{

class Frame;
struct Context;

/// @brief Add `n` constraints owned by an atom of type `type` to a per-type
///        tally (the `count_constraints_by_type` accumulator), growing it.
/// @throws std::invalid_argument for a negative type id.
inline void tally_constraints(std::vector<BigInt>& by_type, int type, BigInt n)
{
    if (type < 0)
        throw std::invalid_argument("count_constraints_by_type: negative atom type id " + std::to_string(type));
    if (by_type.size() <= static_cast<std::size_t>(type))
        by_type.resize(static_cast<std::size_t>(type) + 1, 0);
    by_type[static_cast<std::size_t>(type)] += n;
}

/// @brief A component that constrains the system, and therefore removes degrees
///        of freedom from it.
///
/// Temperature is `T = 2 KE / (Ndof kB)`. A rigid
/// water molecule has 6 degrees of freedom, not 9: SETTLE removes 3 (two O-H bond
/// lengths and the H-O-H angle). With `3N - 3` instead, the reported temperature and the target
/// kinetic energy `Ndof kB T / 2` of every thermostat would be wrong.
///
/// The count depends on the frame, so the driver asks for it after the frame is bound and before
/// any component builds: thermostats cache `Ndof` in their own `build()`.
class ConstraintProvider
{
  public:
    virtual ~ConstraintProvider() = default;

    /// @brief Number of scalar constraints this component imposes, GLOBALLY.
    ///
    /// The count must be the whole system's, not this rank's share: `Ndof` is a
    /// global quantity, and the thermostats that consume it are driving a global
    /// kinetic target. The Context is passed because under domain decomposition the
    /// implementation has to know which rows of the frame are actually this rank's
    /// (`frame.nlocal()` is NOT the owner count — the tail is ghost slack) and
    /// which communicator to reduce over.
    ///
    /// @param ctx Execution context (decomposition, MPI size).
    /// @param frame The bound system state.
    /// @return Count of independent scalar constraints (e.g. 3 per rigid water).
    [[nodiscard]] virtual int n_constraints(const cpu::Context& ctx, const cpu::Frame& frame) const = 0;

    /// @brief Add this rank's constraints to `by_type`, keyed by the
    ///        force-field type (`kAtom_type`) of the atom that owns each
    ///        constraint — the row holding the bond, the angle centre, the
    ///        water oxygen, the frozen atom.
    ///
    /// A group thermostat counts its degrees of freedom as follows: a
    /// constraint belongs to a group when its owning (central) atom does. Only
    /// OWNED rows are scanned and `by_type` is grown as needed; the driver sums
    /// the ranks once (`ctx.md.n_constraints_by_type`), so the per-type total
    /// equals `n_constraints` summed over the types.
    /// @param ctx Execution context.
    /// @param frame The bound system state.
    /// @param by_type Per-type counts, indexed by type id; accumulated into.
    virtual void count_constraints_by_type(const cpu::Context& ctx, const cpu::Frame& frame,
                                           std::vector<BigInt>& by_type) const = 0;

    /// @brief Atoms of zero mass whose positions this component sets.
    /// @return Global count; 0 for a constraint between atoms with mass.
    [[nodiscard]] virtual int n_massless_sites() const { return 0; }
};

} // namespace ATV::cpu
