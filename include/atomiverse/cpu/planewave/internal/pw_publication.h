#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::pw::internal {

template <class ForceAt>
void add_london(PWResult& result, double energy_ha, const double* virial_ha,
                double volume, std::vector<std::array<double, 3>>* forces,
                std::array<double, 6>* stress, ForceAt force_at) {
    result.energy_ha += energy_ha;
    result.energy = result.energy_ha / qe_units::rydberg_to_hartree;
    if (forces)
        for (std::size_t atom = 0; atom < forces->size(); ++atom)
            for (int axis = 0; axis < 3; ++axis)
                (*forces)[atom][axis] += force_at(atom, axis) * units::kHartreePerBohrInEvPerAngstrom;
    if (stress)
        for (int lane = 0; lane < 6; ++lane)
            (*stress)[lane] += virial_ha[lane] * units::kHartreeInEv / volume;
}

template <class Evaluate>
PWResult& publish_forces(Frame& frame, bool with_stress, Evaluate evaluate) {
    auto publish = [&](Frame& native) -> PWResult& {
        std::vector<std::array<double, 3>> force;
        std::array<double, 6> sigma{};
        auto& result = evaluate(native, &force, with_stress ? &sigma : nullptr);
        if (with_stress)
            for (int lane = 0; lane < 6; ++lane)
                native.meta.get(kStress)[lane] = sigma[lane] * native.box.volume();
        auto fx = native.span(kAtom_fx), fy = native.span(kAtom_fy), fz = native.span(kAtom_fz);
        for (int atom = 0; atom < native.nlocal(); ++atom) {
            fx[atom] = force[atom][0];
            fy[atom] = force[atom][1];
            fz[atom] = force[atom][2];
        }
        native.meta.get(kEnergy) = result.energy * qe_units::rydberg_to_ev;
        return result;
    };
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", publish);
    return publish(frame);
}

} // namespace ATV::cpu::pw::internal
