/// @file core/shake_chain.h
/// @brief Non-owning SHAKE registration for the Nosé–Hoover drift stage.
#pragma once

namespace ATV::md::internal {

// Keep build order and allow repeated build or destroy on the same solver.
template <class Solver>
struct ShakeChain {
    static Solver** find(Solver*& head, Solver* solver) {
        auto** link = &head;
        while (*link && *link != solver)
            link = &(*link)->next_shake_;
        return link;
    }

    static void unlink(Solver*& head, Solver* solver) {
        auto** link = find(head, solver);
        if (*link)
            *link = solver->next_shake_;
        solver->next_shake_ = nullptr;
    }
};

} // namespace ATV::md::internal
