/// @file cpu/planewave/internal/pw_forces.h
/// @brief Analytic ionic forces for plane-wave DFT (local HF + Ewald + KB).
///
/// After one SCF, F_I = F_I^loc + F_I^nl + F_I^Ewald. Plane waves are
/// cell-fixed (no AO Pulay). See `pw-breadth-01-analytic-forces` spec.
#pragma once

#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include <array>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

struct FinalBandState;
class EwaldSummation;

/// Forces from one completed unstrained final-band state; no SCF or band solve.
/// The state and optional ionic terms must belong to this exact geometry.
/// Inputs are immutable; only local nonlocal-band contributions are MPI summed.
std::vector<std::array<double, 3>> pw_forces_from_bands(
    const cpu::Frame& frame, const PWIons& ions,
    const GVectorList& density_modes, std::span<const GVectorList> modes,
    std::span<const KBProjectors> projectors, const FinalBandState& bands,
    const EwaldSummation* ionic = nullptr,
    std::vector<double>* nonlocal_out = nullptr);

// Both standalone solvers return forces in eV/Å and stress in eV/Å³.
// Publish the extensive virial before converting back to the run style.
template <class Method, class Evaluate>
PWResult& publish_forces(Frame& frame, bool with_stress, Method& method,
                         Evaluate evaluate, PWResult& result) {
    auto publish = [&](Frame& native) {
        std::vector<std::array<double, 3>> forces;
        std::array<double, 6> sigma{};
        (method.*evaluate)(native, &forces, with_stress ? &sigma : nullptr);
        if (with_stress) {
            auto& virial = native.meta.get(kStress);
            const double volume = native.box.volume();
            for (std::size_t i = 0; i < sigma.size(); ++i)
                virial[i] = sigma[i] * volume;
        }
        auto fx = native.span(kAtom_fx), fy = native.span(kAtom_fy),
             fz = native.span(kAtom_fz);
        for (int i = 0; i < native.nlocal(); ++i) {
            fx[i] = forces[i][0];
            fy[i] = forces[i][1];
            fz[i] = forces[i][2];
        }
        native.meta.get(kEnergy) = result.energy * qe_units::rydberg_to_ev;
    };
    if (units::needs_conversion(frame, "electronic"))
        units::evaluate_in(frame, "electronic", publish);
    else
        publish(frame);
    return result;
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
