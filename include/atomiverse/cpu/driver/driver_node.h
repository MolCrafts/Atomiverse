/// @file cpu/driver/driver_node.h
/// @brief cpu::DriverNode — non-template polymorphic base for nestable loop nodes.
///
/// A Driver is an executable node (build → launch × N → destroy). Type erasure
/// lives at the **node** boundary so a Plan slot can hold a component or a
/// nested driver without agreeing on Phase enums. `Driver<PhaseEnum>`
/// implements this interface; the Plan / Runtime dispatch through it.
///
/// @see Driver::run_nested for the status-isolation contract (an inner
///      loop cannot stop its enclosing loop).
#pragma once

#include "atomiverse/core/input_change.h"
#include "atomiverse/core/precision.h"

namespace ATV
{
template <typename Component>
struct Plan;
namespace cpu
{

class Component;
class Evaluate;
class Runtime;
struct Context;
class Frame;
class TimestepConsumer;

/// @brief Erased base for a nestable CPU loop node.
///
/// Pure virtuals are the three nested lifecycle ops (compile+build_plan /
/// run_nested / destroy_plan), plus a default inner budget for
/// `on(phase).add(driver, budget=-1)`.
class DriverNode
{
  public:
    virtual ~DriverNode() = default;

    /// @brief Supply the list for a one-shot evaluation of this method.
    /// @param pass Evaluate owned by single_point, never an explicit parent driver.
    /// @param frame Current geometry in run units.
    virtual void register_standalone_neighbors(Evaluate& /*pass*/, Frame& /*frame*/) {}

    /// @brief Compile this loop's Plan and build its components on `rt`.
    /// @param rt Parent Runtime — one Runtime for the whole driver tree.
    virtual void build_on(Runtime& rt) = 0;

    /// @brief Run this loop on a borrowed Runtime / Context / Frame.
    /// @param ctx Parent Context (re-pointed at this loop's status while nested).
    /// @param f   System state.
    /// @param budget Iteration budget for this nested run.
    /// @return Iterations actually executed (≤ budget).
    virtual BigInt run_nested_erased(Context& ctx, Frame& f, BigInt budget) = 0;

    /// @brief Destroy this loop's components on `rt` (reverse Plan order).
    /// @param rt Parent Runtime.
    virtual void destroy_on(Runtime& rt) = 0;

    /// Synchronize live bindings before the enclosing tree begins dispatch.
    virtual void refresh_on(Runtime& /*unused*/) {}
    [[nodiscard]] virtual bool supports_input_changes(InputChange changes) const
    {
        return !has_input_change(changes, InputChange::Identity);
    }
    virtual void invalidate_inputs(InputChange /*unused*/, Runtime& /*unused*/) {}

    /// Only plans sharing the enclosing Runtime participate in its contracts.
    [[nodiscard]] virtual const Plan<Component>* execution_plan() const { return nullptr; }

    /// @brief Default nested-run budget when the caller passes budget < 0.
    /// @return Preset-specific default (0 unless overridden).
    [[nodiscard]] virtual BigInt default_budget() const { return 0; }

    /// Energy/force and clock contracts survive node type erasure.
    [[nodiscard]] virtual bool provides_energy() const { return false; }
    [[nodiscard]] virtual bool provides_force() const { return false; }
    virtual TimestepConsumer* timestep_consumer() { return nullptr; }

    /// @brief A line-search trial of this loop is as good as a committed run.
    ///
    /// Same contract as `Component::trial_invariant`, forwarded by the
    /// nested-slot adapter so a minimizer can keep the accepted trial of a
    /// nested method instead of replaying it. Opt-in: false by default.
    [[nodiscard]] virtual bool trial_invariant() const { return false; }

    /// @brief Does anything in this loop resolve global tags at run time?
    ///
    /// Asked once, before the frame is bound, so `DomainRuntime` can decide
    /// whether the Frame tag index may be released. A nested node has to be
    /// able to answer for its own components: the release happens at
    /// `Runtime::set_frame`, which is one call above the whole tree.
    /// @see cpu::Component::requires_tag_index
    [[nodiscard]] virtual bool requires_tag_index() const { return false; }
    [[nodiscard]] virtual bool requires_full_frame() const { return false; }
};

} // namespace cpu
} // namespace ATV
