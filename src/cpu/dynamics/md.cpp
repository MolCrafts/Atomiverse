/// @file cpu/dynamics/md.cpp
#include "atomiverse/cpu/dynamics/md.h"

#include "atomiverse/cpu/component/barostat.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/thermostat.h"
#include "atomiverse/cpu/dynamics/fix_move.h"

namespace ATV::cpu::md
{

void MD::resolve_driven_types_()
{
    using ATV::md::Phase;
    driven_types_.clear();
    const auto& slots = plan().slots;
    const auto& initial = slots[slot_of(Phase::initial_integrate)].ops;
    const auto& post = slots[slot_of(Phase::post_force)].ops;
    for (const auto* component : plan().components())
    {
        const auto* move = dynamic_cast<const FixMove*>(component);
        if (!move)
            continue;
        if (std::ranges::find(driven_types_, move->type_id()) != driven_types_.end())
            throw std::invalid_argument("FixMove: register only one motion per type_id");
        const auto bound = [move](const auto& op) { return op.component == move; };
        if (std::ranges::count_if(initial, bound) != 1 || std::ranges::count_if(post, bound) != 1)
            throw std::invalid_argument("FixMove: register both phases once with set_observer");
        driven_types_.push_back(move->type_id());
    }
    if (driven_types_.empty())
        return;

    // Check the actual order, including explicit on(phase) registrations.
    const auto verlet = [](const auto& op) { return dynamic_cast<const VelocityVerlet*>(op.component) != nullptr; };
    const auto& final = slots[slot_of(Phase::final_integrate)].ops;
    if (respa_ || std::ranges::count_if(initial, verlet) != 1 || final.size() != 1 || !verlet(final.front()) ||
        !slots[slot_of(Phase::post_integrate)].ops.empty())
        throw std::invalid_argument("FixMove: use ordinary VelocityVerlet without other integration modifiers");

    for (const auto& op : initial)
    {
        if (!verlet(op) && !dynamic_cast<const FixMove*>(op.component) &&
            !dynamic_cast<const InitVelocity*>(op.component))
            throw std::invalid_argument("FixMove: conflicting integration component " + op.component->name());
    }

    bool projected = false;
    for (const auto& op : post)
    {
        if (dynamic_cast<const FixMove*>(op.component))
        {
            projected = true;
        }
        else if (projected && !dynamic_cast<const cpu::Observer*>(op.component))
        {
            throw std::invalid_argument("FixMove: cannot apply " + op.component->name() + " after force projection");
        }
    }
    for (const auto& op : slots[slot_of(Phase::end_of_step)].ops)
    {
        if (dynamic_cast<const cpu::Thermostat*>(op.component) || dynamic_cast<const cpu::Barostat*>(op.component) ||
            dynamic_cast<const ZeroMomentum*>(op.component))
            throw std::invalid_argument("FixMove: remove the global update " + op.component->name());
    }
}

} // namespace ATV::cpu::md
