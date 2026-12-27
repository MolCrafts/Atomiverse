#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf::internal {
inline void validate_ts_damping(double sr, double damping) {
    if (!std::isfinite(sr) || sr <= 0 || !std::isfinite(damping)
        || damping <= 0)
        throw std::invalid_argument(
            "TS requires finite positive damping parameters");
}

// Add the correction once to the bare RHF result, in electronic units.
inline void apply_ts_correction(Frame& frame, GradientResult& result,
                                const GradientResult& correction) {
    result.energy += correction.energy;
    result.forces += correction.forces;
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = result.energy;
    int d = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
        auto column = frame.span(key);
        for (size_t i = 0; i < frame.nlocal(); i++)
            column[i] = result.forces(i, d);
        ++d;
    }
}
} // namespace ATV::cpu::scf::internal
