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
class EwaldSummation;

/// @brief Add the Kleinman–Bylander nonlocal force of one k-point block.
///
/// With overlaps c_{bi} = Σ_G β_i(G)* ψ_b(G) and the derivative panels
/// ∂β_i/∂R_α = −i q_α β_i (q = G + k), F_α += −2 Σ_b w_k f_b Re[(D c)* ∂c/∂R_α],
/// QE `PW/src/force_us.f90:force_us`. All bands of one projector channel are
/// contracted with one complex GEMM per panel. The force+stress path forms
/// the same moments inside `nonlocal_frozen_virial` (frozen_operator_virial.h)
/// to share its overlaps; a change to either must keep the two in step.
/// @param modes Wavefunction G-sphere of the block's k-point (q in 1/Bohr).
/// @param projectors Per-atom KB projector panels (β_G, D [Ha]) on @p modes.
/// @param bands Final band coefficients, occupations and k weight.
/// @param forces_ha_bohr Per-atom accumulator [Ha/Bohr]; one entry per atom
///        of @p projectors, incremented in place.
void accumulate_nl_forces_k(const GVectorList& modes,
                            KBProjectorView projectors,
                            const FinalBandBlock& bands,
                            std::vector<Vec3>& forces_ha_bohr);

/// @brief Forces from one completed unstrained final-band state; no SCF or
///        band solve.
///
/// The state and optional ionic terms must belong to this exact geometry.
/// Inputs are immutable; only local nonlocal-band contributions are MPI
/// summed. The KB term comes either from @p projectors (force-only path,
/// `accumulate_nl_forces_k`) or, when @p projectors is empty, from
/// @p kb_ha_bohr already contracted by the analytic virial's moments
/// (force+stress path); passing both is rejected.
/// @param frame Geometry (atom count and order).
/// @param ions Ionic data of the same geometry (Bohr).
/// @param density_modes Density G-sphere of @p bands.orbital_density_G.
/// @param modes Wavefunction G-spheres, one per k-point.
/// @param projectors KB panels per k-point, or empty to use @p kb_ha_bohr.
/// @param bands Final-band state.
/// @param ionic Optional Ewald term of the same geometry.
/// @param kb_ha_bohr Rank-local KB forces [Ha/Bohr] per atom from
///        `nonlocal_frozen_virial`, or empty.
/// @return Total forces per atom [eV/Å].
std::vector<std::array<double, 3>> pw_forces_from_bands(
    const cpu::Frame& frame, const PWIons& ions,
    const GVectorList& density_modes, std::span<const GVectorList> modes,
    std::span<const KBProjectors> projectors, const FinalBandState& bands,
    const EwaldSummation* ionic = nullptr, std::vector<Vec3> kb_ha_bohr = {});

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
