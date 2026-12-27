#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"

#include <stdexcept>
#include <utility>

// The GIL protects entry and exit. While a solver releases it, another
// Python call must not touch the same CUDA reference.
template <class Reference>
struct ReferenceUse {
    Reference& ref;
    explicit ReferenceUse(Reference& r) : ref(r) {
        if constexpr (requires { ref.in_use; }) {
            if (std::exchange(ref.in_use, true))
                throw std::runtime_error("CUDA HF reference already in use");
            ref.snapshot.reset();
        }
    }
    ~ReferenceUse() {
        if constexpr (requires { ref.in_use; })
            ref.in_use = false;
    }
};

// A post-SCF run can replace the reference determinant. Keep its Python
// handle (retained by keep_alive) alongside the native solver so observers
// see the same completion boundary as a direct mean-field run.
template <class Solver, class Reference, void (*Check)() = nullptr>
struct ReferenceRun {
    Reference& reference;
    Solver solver;

    template <class... Args>
    explicit ReferenceRun(Reference& ref, Args&&... args)
        : reference(ref), solver(ref.method, std::forward<Args>(args)...) {}

    template <class... Args>
    auto run(nb::object frame, Args... args) {
        ReferenceUse guard(reference);
        if constexpr (Check != nullptr)
            Check();
        if constexpr (requires { reference.mark_completed(); })
            reference.completed = false;
        auto fref = borrow_molpy_frame(frame);
        auto work = ATV::cpu::from_molpy(*fref);
        auto result = [&] {
            nb::gil_scoped_release release;
            return solver.run(work, args...);
        }();
        ATV::cpu::to_molpy(work, *fref);
        if constexpr (requires { reference.mark_completed(); })
            reference.mark_completed();
        return result;
    }
};
