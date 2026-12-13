/// @file cpu/planewave/internal/pw_forces.h
/// @brief Analytic ionic forces for plane-wave DFT (local HF + Ewald + KB).
///
/// After one SCF, F_I = F_I^loc + F_I^nl + F_I^Ewald. Plane waves are
/// cell-fixed (no AO Pulay). See `pw-breadth-01-analytic-forces` spec.
#pragma once

#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include <array>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw_solver.h"

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

struct FinalBandState;
struct FinalBandBlock;
void accumulate_nl_forces_k(const GVectorList& modes, KBProjectorView projectors,
                            const FinalBandBlock& bands,
                            std::vector<Vec3>& forces_ha_bohr);
class EwaldSummation;

struct ForceBreakdown {
    std::vector<std::array<double, 3>> without_kb_ha_bohr;
    std::vector<std::array<double, 3>> kb_ha_bohr;

    std::vector<std::array<double, 3>> forces_ev_angstrom;
    std::array<double, 6> stress_ev_angstrom3{};

    void resize(std::size_t atoms) {
        without_kb_ha_bohr.resize(atoms);
        kb_ha_bohr.resize(atoms);
    }

    template <class Method>
    const PWResult& evaluate(Method& method, const Frame& frame) {
        method.evaluate_(frame, &forces_ev_angstrom, &stress_ev_angstrom3, this);
        return method.last_result();
    }
};

/// Forces from one completed unstrained final-band state; no SCF or band solve.
/// The state and optional ionic terms must belong to this exact geometry.
/// Inputs are immutable; only local nonlocal-band contributions are MPI summed.
std::vector<std::array<double, 3>> pw_forces_from_bands(
    const cpu::Frame& frame, const PWIons& ions,
    const GVectorList& density_modes, std::span<const GVectorList> modes,
    std::span<const KBProjectors> projectors, const FinalBandState& bands,
    const EwaldSummation* ionic = nullptr, ForceBreakdown* breakdown = nullptr,
    std::vector<Vec3> local_kb_ha_bohr = {});

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
