/// @file core/plan.h
/// @brief Plan + PlanBuilder -- execution plan compilation. CUDA-free.
///
/// The Plan is the compiled schedule that bridges Facade and Backend.
/// PlanBuilder resolves bindings into sorted StageSlots. Built once,
/// executed many times.
///
/// Every slot holds a Component*. A nested loop enters through the private
/// slot built by `on(phase).add`; this header never names a loop-node type.
///
/// @see Driver::build() for how Plans are created
/// @see Backend::step() for how Plans are executed
#pragma once

#include <cstdint>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/types.h"

namespace ATV
{

/// @brief One resolved operation within a StageSlot.
/// @tparam Component Component base type (cpu::Component or cuda::Component).
template <typename Component>
struct Operation
{
    Component* component = nullptr;               ///< Plugin occupying this slot.
    Scheduling scheduling = Scheduling::blocking; ///< Cached scheduling.
    int frequency = 0;                            ///< Cached frequency (0 = every step).
    /// Cached cadence phase: launched when `step % frequency ==
    /// frequency_phase` (`step` the zero-based index of the step in progress).
    /// End-of-step output sets `frequency - 1`, i.e. it fires after every
    /// `frequency`-th completed step.
    int frequency_phase = 0;
    std::uint64_t force_revision = 0; ///< Force parameters at plan compilation.
    bool operator==(const Operation&) const = default;
};

/// @brief All operations for one phase, sorted by order.
/// @tparam Component Component base type.
template <typename Component>
struct StageSlot
{
    int phase{};                           ///< Phase index within the driver's Phase enum.
    std::vector<Operation<Component>> ops; ///< Operations sorted by registration order.

    /// @brief Compiled per-phase force policy — the phase runs energy-only
    /// when false.
    ///
    /// Stamped once by `cpu::Driver::build()` from its
    /// `phase_wants_forces(PhaseEnum)` hook, so the decision costs a build-time
    /// pass and never a per-step branch. The Runtime ANDs it with the Context's
    /// nesting channel (`ExecServices::forces_requested`) into every
    /// `LaunchContext` this slot launches, and a force-writing component skips
    /// its gradient when the result is false (MC's trial `energy` phase — the
    /// Metropolis test scores an energy and discards the move).
    /// Default true: every other phase asks for forces.
    bool forces_requested = true;
    /// @brief Whether this phase requests stress/virial output.
    bool stress_requested = true;
    bool operator==(const StageSlot&) const = default;
};

/// @brief Compiled execution plan -- the schedule between Facade and Backend.
///
/// Contains one StageSlot per phase. Built once by PlanBuilder, then
/// executed many times by Backend::step().
///
/// @tparam Component Component base type.
template <typename Component>
struct Plan
{
    std::vector<StageSlot<Component>> slots; ///< One StageSlot per phase.
    /// Objects with lifecycle but no scheduled launch (e.g. polled criteria).
    std::vector<Component*> lifecycle_only;
    /// @brief Workflow this Plan was compiled for. MD uses the Verlet
    ///        `nflag` comm block in `Runtime::step`; other kinds walk slots
    ///        linearly. Stamped by `Driver::build()` from `kind_of(Phase)`.
    PhaseKind kind = PhaseKind::Evaluate;
    /// @brief Names of the phases of the Phase enum this Plan was compiled
    ///        for, indexed by slot (`phase_names(PhaseEnum{})`). Stamped by
    ///        `Driver::build()` with `kind`; profile keys are made of them.
    std::vector<std::string> phase_names;

    /// @brief Name of a phase slot (its decimal index when unnamed).
    /// @param slot Phase slot.
    /// @return Phase name.
    [[nodiscard]] std::string phase_name(int slot) const
    {
        if (slot >= 0 && static_cast<std::size_t>(slot) < phase_names.size())
            return phase_names[static_cast<std::size_t>(slot)];
        return std::to_string(slot);
    }

    /// @brief Profile node name of this loop: the lower-case workflow name
    ///        ("md", "minimizer", "evaluate", "vib", "sampling", "path", "scf").
    /// @return Node name.
    [[nodiscard]] std::string node_name() const
    {
        std::string name = phase_kind_name(kind);
        for (char& ch : name)
            ch = static_cast<char>((ch >= 'A' && ch <= 'Z') ? ch - 'A' + 'a' : ch);
        return name;
    }

    bool requires_full_frame = false;
    /// Some component of this plan reads the system stress (a barostat, a
    /// pressure criterion). Expensive stress sources (electronic structure)
    /// compute their virial only when this is set.
    bool stress_consumed = false;
    bool operator==(const Plan&) const = default;

    /// Unique objects in construction order; phase bindings remain untouched.
    [[nodiscard]] std::vector<Component*> components() const
    {
        std::vector<Component*> objects;
        std::unordered_set<Component*> seen;
        for (const auto& slot : slots)
        {
            for (const auto& op : slot.ops)
            {
                if (op.component && seen.insert(op.component).second)
                    objects.push_back(op.component);
            }
        }
        for (auto* c : lifecycle_only)
        {
            if (c && seen.insert(c).second)
                objects.push_back(c);
        }
        return objects;
    }
};

/// @brief Compiles bindings into a Plan.
///
/// Collects binding entries (phase + order + component), then sorts
/// operations within each phase by order value (stable sort).
///
/// @tparam Component Component base type.
/// @see Driver::build() which uses PlanBuilder internally
template <typename Component>
class PlanBuilder
{
  public:
    /// @brief Binding entry: associates a node with a phase and order.
    struct Entry
    {
        int phase{};                    ///< Target phase index.
        int order{};                    ///< Ordering within phase (lower = earlier).
        Component* component = nullptr; ///< Plugin occupying the slot.
    };

    /// @brief Register a binding entry.
    /// @param entry Binding to register.
    void add(Entry entry) { entries_.push_back(entry); }

    /// @brief Compile all registered bindings into a Plan.
    /// @param phase_count Number of phases (typically PhaseEnum::COUNT).
    /// @return Compiled Plan with sorted operations per phase.
    /// @throws std::runtime_error If a binding targets an invalid phase.
    Plan<Component> build(int phase_count)
    {
        Plan<Component> plan;
        plan.slots.resize(phase_count);
        for (int p = 0; p < phase_count; ++p)
            plan.slots[p].phase = p;

        struct SE
        {
            int order;
            Operation<Component> op;
        };
        std::vector<std::vector<SE>> slot_entries(phase_count);

        for (auto& e : entries_)
        {
            if (e.phase < 0 || e.phase >= phase_count)
            {
                const std::string who = e.component ? e.component->name() : std::string("plugin");
                throw std::runtime_error("Node '" + who + "' binds to invalid phase " + std::to_string(e.phase));
            }
            if (!e.component)
            {
                throw std::runtime_error("PlanBuilder: null component at phase " + std::to_string(e.phase));
            }
            Operation<Component> op;
            op.component = e.component;
            op.scheduling = e.component->scheduling();
            op.frequency = e.component->frequency();
            // Optional on a component type (contract probes omit it).
            if constexpr (requires { e.component->frequency_phase(); })
                op.frequency_phase = e.component->frequency_phase();
            if constexpr (requires { e.component->force_revision(); })
                op.force_revision = e.component->force_revision();
            slot_entries[e.phase].push_back({e.order, op});
        }

        for (int p = 0; p < phase_count; ++p)
        {
            std::stable_sort(slot_entries[p].begin(), slot_entries[p].end(),
                             [](const SE& a, const SE& b) { return a.order < b.order; });
            for (auto& se : slot_entries[p])
                plan.slots[p].ops.push_back(se.op);
        }

        return plan;
    }

  private:
    std::vector<Entry> entries_; ///< Accumulated binding entries.
};

} // namespace ATV
