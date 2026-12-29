/// @file cuda/driver/plan_walk.cuh
/// @brief What the CUDA Backend does with a whole Plan: build and release its
///        components, and visit the slots that prepare the first forces.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"

namespace ATV::cuda
{

/// @brief Ledger of the components a Backend has built. Nested plans
/// acquire references to instances; bindings never acquire resources.
template <typename Component>
class ComponentLifecycle
{
  public:
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    template <typename Build, typename Destroy>
    void build(const Plan<Component>& plan, Build&& build_one, Destroy&& destroy_one)
    {
        std::vector<Component*> acquired;
        acquired.reserve(plan.components().size());
        try
        {
            for (auto* component : plan.components())
            {
                auto it = find_(component);
                if (it != entries_.end())
                {
                    ++it->references;
                }
                else
                {
                    try
                    {
                        build_one(*component);
                    }
                    catch (...)
                    {
                        // build may have acquired only part of its resources.
                        destroy_one(*component);
                        throw;
                    }
                    entries_.push_back({component, 1});
                }
                acquired.push_back(component);
            }
        }
        catch (...)
        {
            for (auto it = acquired.rbegin(); it != acquired.rend(); ++it)
                release_(*it, destroy_one);
            throw;
        }
    }

    template <typename Destroy>
    void destroy(const Plan<Component>& plan, Destroy&& destroy_one)
    {
        auto components = plan.components();
        for (auto it = components.rbegin(); it != components.rend(); ++it)
            release_(*it, destroy_one);
    }

    template <typename Destroy>
    void destroy_all(Destroy&& destroy_one)
    {
        // Pop before the callback: destroying a nested driver may itself
        // release child plans in this same ledger.
        while (!entries_.empty())
        {
            auto* component = entries_.back().component;
            entries_.pop_back();
            destroy_one(*component);
        }
    }

  private:
    struct Entry
    {
        Component* component;
        std::size_t references;
    };
    auto find_(Component* component)
    {
        return std::find_if(entries_.begin(), entries_.end(),
                            [component](const Entry& e) { return e.component == component; });
    }
    template <typename Destroy>
    void release_(Component* component, Destroy& destroy_one)
    {
        auto it = find_(component);
        if (it == entries_.end() || --it->references != 0)
            return;
        entries_.erase(it);
        destroy_one(*component);
    }
    std::vector<Entry> entries_;
};

/// @brief Initial force schedule of MD and minimization. Force-slot evaluators run normally;
/// other operations opt in through initialize_forces. Integration and
/// ordinary observer/recorder launches are never part of preparation;
/// a recorder's write of the initial state is the separate per-run
/// `setup_output` pass.
template <typename Component, typename Visit>
void prepare_forces(const Plan<Component>& plan, Visit&& visit)
{
    if (plan.kind == PhaseKind::Minimizer)
    {
        for (const auto& slot : plan.slots)
        {
            if (slot.phase != slot_of(ATV::minimizer::Phase::force))
                continue;
            for (const auto& op : slot.ops)
                visit(slot, op, true);
        }
        return;
    }
    if (plan.kind != PhaseKind::MD)
        return;
    for (const auto& slot : plan.slots)
    {
        if (slot.phase < slot_of(ATV::md::Phase::post_integrate) ||
            slot.phase == slot_of(ATV::md::Phase::final_integrate))
            continue;
        for (const auto& op : slot.ops)
            visit(slot, op, slot.phase == slot_of(ATV::md::Phase::force));
    }
}

} // namespace ATV::cuda
