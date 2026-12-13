#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::pw::internal {

template <class Evaluate>
PWResult& evaluate_forces(Frame& frame, bool with_stress, Evaluate evaluate) {
    auto native = [&](Frame& work) -> PWResult& {
        std::vector<std::array<double, 3>> forces;
        std::array<double, 6> sigma{};
        auto& result = evaluate(work, &forces, with_stress ? &sigma : nullptr);
        if (with_stress) {
            auto& virial = work.meta.get(kStress);
            const double volume = work.box.volume();
            for (std::size_t lane = 0; lane < sigma.size(); ++lane)
                virial[lane] = sigma[lane] * volume;
        }
        auto fx = work.span(kAtom_fx), fy = work.span(kAtom_fy),
             fz = work.span(kAtom_fz);
        for (int atom = 0; atom < work.nlocal(); ++atom) {
            fx[atom] = forces[atom][0];
            fy[atom] = forces[atom][1];
            fz[atom] = forces[atom][2];
        }
        work.meta.get(kEnergy) = result.energy * qe_units::rydberg_to_ev;
        return result;
    };
    return units::needs_conversion(frame, "electronic")
               ? units::evaluate_in(frame, "electronic", native)
               : native(frame);
}

} // namespace ATV::cpu::pw::internal
