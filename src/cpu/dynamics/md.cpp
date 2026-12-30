/// @file cpu/dynamics/md.cpp
#include "atomiverse/cpu/dynamics/md.h"

#include "atomiverse/cpu/component/barostat.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/thermostat.h"
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"

namespace ATV::cpu::md
{

bool MD::refresh_pressure_order_()
{
    // Only the categorical integrator slot uses defaults. Leave explicit
    // on(end_of_step) orders alone, even when they match an old default.
    if (!integrator_set_)
        return false;
    for (auto& binding : pending_)
    {
        if (binding.phase != slot_of(ATV::md::Phase::end_of_step))
            continue;
        const auto* nh = dynamic_cast<const NoseHooverNH*>(binding.component);
        if (!nh)
            continue;
        const auto defaults = nh->default_bindings();
        const auto current = std::ranges::find(defaults, binding.phase, &DefaultBinding::phase);
        if (current == defaults.end() || current->order == binding.order)
            return false;
        this->require_mutable_();
        binding.order = current->order;
        return true;
    }
    return false;
}

void MD::compile_schedule_(const Plan<cpu::Component>& schedule)
{
    using ATV::md::Phase;
    std::vector<int> driven;
    const auto& slots = schedule.slots;
    const auto& initial = slots[slot_of(Phase::initial_integrate)].ops;
    const auto& post = slots[slot_of(Phase::post_force)].ops;
    for (const auto* component : schedule.components())
    {
        const auto* move = dynamic_cast<const FixMove*>(component);
        if (!move)
            continue;
        if (std::ranges::find(driven, move->type_id()) != driven.end())
            throw std::invalid_argument("FixMove: register only one motion per type_id");
        const auto bound = [move](const auto& op) { return op.component == move; };
        if (std::ranges::count_if(initial, bound) != 1 || std::ranges::count_if(post, bound) != 1)
            throw std::invalid_argument("FixMove: register both phases once with set_observer");
        driven.push_back(move->type_id());
    }
    if (!driven.empty())
    {
        // Check the actual order, including explicit on(phase) registrations.
        const auto verlet = [](const auto& op) { return dynamic_cast<const VelocityVerlet*>(op.component) != nullptr; };
        const auto& final = slots[slot_of(Phase::final_integrate)].ops;
        if (respa_ || std::ranges::count_if(initial, verlet) != 1 || final.size() != 1 || !verlet(final.front()) ||
            !slots[slot_of(Phase::post_integrate)].ops.empty())
            throw std::invalid_argument("FixMove: use ordinary VelocityVerlet without other integration modifiers");

        for (const auto& op : initial)
        {
            if (!verlet(op) && !dynamic_cast<const FixMove*>(op.component) &&
                !dynamic_cast<const InitVelocity*>(op.component) && !dynamic_cast<const Deform*>(op.component))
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
                throw std::invalid_argument("FixMove: cannot apply " + op.component->name() +
                                            " after force projection");
            }
        }
        for (const auto& op : slots[slot_of(Phase::end_of_step)].ops)
        {
            if (dynamic_cast<const cpu::Thermostat*>(op.component) ||
                dynamic_cast<const cpu::Barostat*>(op.component) || dynamic_cast<const ZeroMomentum*>(op.component))
                throw std::invalid_argument("FixMove: remove the global update " + op.component->name());
        }
    }

    // Use the compiled order, including explicit phase registrations.
    bool extended_energy = false;
    for (const auto& op : slots[slot_of(Phase::end_of_step)].ops)
    {
        if (dynamic_cast<const NoseHooverNH*>(op.component))
            extended_energy = true;
        if (auto* bath = dynamic_cast<Berendsen*>(op.component))
            bath->follows_mtk_ = extended_energy;
    }

    // Keep the published span valid until the entire replacement has passed.
    driven_types_ = std::move(driven);
    if (live_ && !attached_runtime_)
        this->backend_->context().md.driven_types = driven_types_;
}

} // namespace ATV::cpu::md
