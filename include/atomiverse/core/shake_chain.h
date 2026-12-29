/// @file core/shake_chain.h
/// @brief Non-owning SHAKE registration for the Nosé–Hoover drift stage.
#pragma once

namespace ATV::md::internal
{

// Ordinary force predictions use the velocity at startup or after a half kick.
enum class ShakeVelocity
{
    Full,
    Half
};

// Keep build order and allow repeated build or destroy on the same solver.
template <class Solver>
struct ShakeChain
{
    static Solver** find(Solver*& head, Solver* solver)
    {
        auto** link = &head;
        while (*link && *link != solver)
            link = &(*link)->next_shake_;
        return link;
    }

    static void apply(Solver* head, const auto& ctx, const auto& drift)
    {
        for (auto* solver = head; solver; solver = solver->next_shake_)
            solver->solve_shake_(ctx, drift);
    }

    static void unlink(Solver*& head, Solver* solver)
    {
        auto** link = find(head, solver);
        if (*link)
            *link = solver->next_shake_;
        solver->next_shake_ = nullptr;
    }
};

} // namespace ATV::md::internal
