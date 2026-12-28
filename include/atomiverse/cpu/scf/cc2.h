/// @file cpu/scf/cc2.h
/// @brief Canonical closed-shell CC2 correlation energy (public API).
///
/// User path: `CC2<RHF>{rhf}.calc_energy(frame)` after (or driving) a closed-shell
/// RHF reference. Approximate coupled-cluster doubles of Christiansen, Koch
/// & Jørgensen, Chem. Phys. Lett. **243**, 409 (1995): full singles residual,
/// doubles residual truncated to at most linear in T₂. The product loop is
/// `cpu::scf::CC2` (`Driver<cc::Phase>`). Hartree stays on `CC2Result`;
/// `calc_energy(Frame&)` writes eV to `kEnergy`.
#pragma once

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Closed-shell CC2 energy on a converged RHF reference.
struct CC2Result {
    /// @brief CC2 correlation energy E_CC2 − E_HF [Hartree] (≤ 0).
    double e_corr = 0.0;
    /// @brief Total energy E_HF + E_corr [Hartree].
    double e_tot = 0.0;
    /// @brief Jacobi micro-iterations used to converge the amplitudes.
    int iterations = 0;
    /// @brief True when max|Δt₁| and max|Δt₂| fell below the internal tol.
    bool converged = false;
};

} // namespace scf
} // namespace cpu
} // namespace ATV
