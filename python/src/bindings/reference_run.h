#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <utility>

// A post-SCF run can replace the reference determinant. Keep its Python
// handle (retained by keep_alive) alongside the native solver so observers
// see the same completion boundary as a direct mean-field run.
template <class Solver, class Reference, void (*Check)() = nullptr>
struct ReferenceRun
{
    Reference& reference;
    Solver solver;

    template <class... Args>
    explicit ReferenceRun(Reference& ref, Args&&... args)
        : reference(ref), solver(ref.method, std::forward<Args>(args)...)
    {
    }

    template <class... Args>
    auto run(const nb::object& frame, Args... args)
    {
        return invoke(frame, [&](auto& work) { return solve_(solver, work, args...); });
    }

    /// An evaluator computes an energy, a propagation runs.
    template <class S, class... Args>
    static auto solve_(S& method, Args&&... args)
    {
        if constexpr (requires { method.calc_energy(args...); })
        {
            return method.calc_energy(args...);
        }
        else
        {
            return method.run(args...);
        }
    }

    template <class Action>
    auto invoke(const nb::object& frame, Action action)
    {
        if constexpr (Check != nullptr)
            Check();
        // CUDA reference handles do not track Python observer readiness.
        if constexpr (requires { reference.mark_completed(); })
            reference.completed = false;
        auto fref = borrow_molpy_frame(frame);
        auto work = ATV::cpu::from_molpy(*fref);
        auto result = [&] {
            nb::gil_scoped_release release;
            return action(work);
        }();
        ATV::cpu::to_molpy(work, *fref);
        if constexpr (requires { reference.mark_completed(); })
            reference.mark_completed();
        return result;
    }
};
