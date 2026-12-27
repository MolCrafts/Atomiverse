/// @brief Shared Python frame boundary for static RHF response.
#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "molpy_frame_bridge.h"
#include "reference_run.h"
#include "result_array.h"
#include <functional>

template <void (*Check)() = nullptr, class Handle, class Solve,
          class... Options>
void bind_rhf_polarizability(nb::class_<Handle, Options...>& rhf, Solve solve) {
    rhf.def(
        "polarizability",
        [solve](Handle& self, nb::object obj) {
            ReferenceUse guard(self);
            if constexpr (Check != nullptr)
                Check();
            if constexpr (requires { self.mark_completed(); })
                self.completed = false;
            auto frame = borrow_molpy_frame(obj);
            auto work = ATV::cpu::from_molpy(*frame);
            const auto alpha = [&] {
                nb::gil_scoped_release release;
                return std::invoke(solve, self.method, work);
            }();
            auto result = to_matrix_array({alpha.data(), alpha.size()}, 3, 3);
            ATV::cpu::to_molpy(work, *frame);
            if constexpr (requires { self.mark_completed(); })
                self.mark_completed();
            return result;
        },
        nb::arg("frame"),
        "Return the static RHF dipole polarizability (3, 3) [a.u.]. "
        "Write the energy only on success and preserve forces.");
}
