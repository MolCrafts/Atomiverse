/// @file cpu/planewave/internal/ground_state.h
/// @brief The `PW` ground state as the input of bands, Berry phases, Wannier
///        functions and linear response.
#pragma once

#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/planewave/pw.h"

#include <memory>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

/// @brief Reject calculations that start from a ground state but lack the
///        TS potential and response.
/// @param method Plane-wave method.
/// @throws std::invalid_argument when `method.dispersion` is TS.
void require_secondary_scf(const PW& method);

/// @brief Copy every `PW` **parameter** into a fresh, unbuilt solver.
///
/// `PW` is move-only because it owns the solver state. A calculation that
/// needs an independent solve of the same method (a displaced geometry, a
/// ground state for post-processing) takes this copy. It must list every
/// public member of `PW`. The immutable potentials are shared.
///
/// @param m Source method, not changed.
/// @return `PW` with equal parameters and no state.
PW copy_pw_params(const PW& m);

/// @brief Ground state of one geometry with its frozen Hamiltonian.
struct GroundState {
    /// Energy [Ry], occupations and the convergence flag of the SCF.
    PWResult scf;
    /// Operator data. The workspace points into it.
    std::unique_ptr<const PWSetup> setup;
    /// Final density with the Hartree and XC potentials it generates, bound to
    /// the density sphere. `V_eff_r` is that of the first spin channel. No
    /// orbitals: `wfc` is empty.
    std::unique_ptr<PWWorkspace> workspace;
    /// Effective potential on the FFT grid [Ha], one entry per spin channel.
    std::vector<xt::xarray<AccReal>> v_eff_r;
};

/// @brief Solve the ground state with the `PW` loop and freeze its potential.
///
/// The potential belongs to the final mixed density, so it is consistent with
/// `workspace->rho_G` and not with the last diagonalization.
///
/// @param frame Geometry in the electronic unit style [Å].
/// @param method Plane-wave method, not changed.
/// @return Ground state. `scf.converged` is false when `method.max_iter` was
///         not enough; the caller must pass the flag on.
/// @throws std::invalid_argument for TS dispersion, and as `PW::calc_energy`.
GroundState solve_ground_state(const cpu::Frame& frame, const PW& method);

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
