/// @file cpu/dynamics/md.cpp
#include "atomiverse/cpu/dynamics/md.h"

#include "atomiverse/cpu/component/barostat.h"
#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/component/thermostat.h"
#include "atomiverse/cpu/dynamics/berendsen.h"
#include "atomiverse/cpu/dynamics/deform.h"
#include "atomiverse/cpu/dynamics/fix_move.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#ifdef ATV_HAS_FEM
#include <typeinfo>

#include "atomiverse/cpu/multiscale/internal/nodal_force.h"
#endif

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

#ifdef ATV_HAS_FEM
namespace
{
void check_projection(const Plan<cpu::Component>& schedule, const cpu::Component* projection, bool respa)
{
    using ATV::md::Phase;
    const auto& slots = schedule.slots;
    const auto& initial = slots[slot_of(Phase::initial_integrate)].ops;
    // Both halves of the same Verlet step must see the constrained forces.
    // Check the sorted slots, since on(phase) can bypass default bindings.
    const auto verlet =
        std::ranges::find_if(initial, [](const auto& op) { return typeid(*op.component) == typeid(VelocityVerlet); });
    if (respa || verlet == initial.end() ||
        verlet > std::ranges::find(initial, projection, &Operation<cpu::Component>::component))
        throw std::invalid_argument("MassProjection: use ordinary VelocityVerlet before the solid");
    const auto require_phases = [&slots](const cpu::Component& member) {
        const auto bindings = member.default_bindings();
        for (const auto& slot : slots)
        {
            if (std::ranges::count(slot.ops, &member, &Operation<cpu::Component>::component) !=
                std::ranges::count(bindings, slot.phase, &DefaultBinding::phase))
            {
                throw std::invalid_argument("MassProjection: register each phase of " + member.name() +
                                            " exactly once with its default bindings");
            }
        }
    };
    require_phases(*projection);
    require_phases(*verlet->component);
    for (const auto& slot : slots)
    {
        for (const auto& op : slot.ops)
        {
            const auto* c = op.component;
            if (c == projection || c == verlet->component || c->verlet_engine() ||
                has_role(c->role(), RoleFlag::FrameImmutable))
                continue;
            // Initialization draws velocities at build, before their first projection.
            if (slot.phase == slot_of(Phase::initial_integrate) && dynamic_cast<const InitVelocity*>(c))
                continue;
            if (slot.phase == slot_of(Phase::pre_force) &&
                (dynamic_cast<const ZeroForces*>(c) || dynamic_cast<const ZeroEnergy*>(c) ||
                 dynamic_cast<const ZeroStress*>(c)))
                continue;
            if (slot.phase == slot_of(Phase::force) && c->provides_force() &&
                !dynamic_cast<const multiscale::internal::NodalForce*>(c))
                continue;
            if (slot.phase == slot_of(Phase::end_of_step) &&
                (dynamic_cast<const ZeroKinetic*>(c) || dynamic_cast<const mpi::Reduce*>(c)))
                continue;
            throw std::invalid_argument("MassProjection: conflicting component " + c->name() + " in " +
                                        schedule.phase_name(slot.phase));
        }
    }
}
} // namespace
#endif

void MD::compile_schedule_(const Plan<cpu::Component>& schedule)
{
    using ATV::md::Phase;
    std::vector<int> driven;
    const auto& slots = schedule.slots;
    const auto& initial = slots[slot_of(Phase::initial_integrate)].ops;
    const auto& post = slots[slot_of(Phase::post_force)].ops;
    const auto components = schedule.components();
    for (const auto* component : components)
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

#ifdef ATV_HAS_FEM
    const auto projected_solid = std::ranges::find_if(components, multiscale::internal::projects_nodes);
    if (projected_solid != components.end())
        check_projection(schedule, *projected_solid, respa_.has_value());
#endif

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
