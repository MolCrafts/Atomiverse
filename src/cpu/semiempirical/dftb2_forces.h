/// @file src/cpu/semiempirical/dftb2_forces.h
/// @brief Analytic nuclear gradient and cell stress of DFTB2 on the mio set.
#pragma once

#include "dftb2_scc.h"

#include <array>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Electron energy shift E.R [eV for V/Å and Å, Ha for atomic units].
inline double field_shift(const std::array<double, 3>& field, double x, double y, double z)
{
    return field[0] * x + field[1] * y + field[2] * z;
}

/// Add the explicit field force and strain derivative. Return the dipole energy [eV].
double add_field(const std::array<double, 3>& field, const std::vector<double>& dq, const StorageReal* x,
                 const StorageReal* y, const StorageReal* z, double volume, bool with_forces,
                 std::array<std::vector<AccReal>, 3>& force, double* stress);

/// Closed-form nuclear gradient (+ optional intensive cell stress) for
/// **collinear spin-resolved** SCC-DFTB2 on the MioSketch tables.
///
/// One assembly serves both spin cases: the restricted closed shell is the
/// degenerate limit \(C^\alpha=C^\beta\), \(\varepsilon^\alpha=\varepsilon^\beta\),
/// \(n_\alpha=n_\beta=n_{\mathrm{occ}}\), \(m\equiv 0\) — i.e.
/// \(P^\alpha=P^\beta=P/2\), \(W^\alpha=W^\beta=W/2\).
///
/// Forces: \(F=-\nabla E\) [eV/Å]. Stress: \(\sigma=-(1/\Omega)\partial
/// E/\partial\varepsilon\) [eV/Å³] Voigt (xx,yy,zz,xy,xz,yz) — the pair virial
/// of the very same bond terms, since affine strain maps every bond
/// \(R\to(1+\varepsilon)R\).
///
/// Per ordered pair \(a<b\) and lattice image \(T\), bond \(R=R_b+T-R_a\):
///
/// | term | contribution to \(\partial E/\partial R\) |
/// | ---- | ----------------------------------------- |
/// | Hellmann–Feynman | \(\sum_\sigma P^\sigma\,\partial H^0/\partial R\) |
/// | Pulay | \(\sum_\sigma[P^\sigma\tfrac12(\varepsilon^\sigma_a+\varepsilon^\sigma_b)-W^\sigma]\,\partial S/\partial R\) |
/// | SCC \(\gamma\) | \(\Delta q_a\Delta q_b\,\partial\gamma_{ab}/\partial R\) (**total** Mulliken \(\Delta q\)) |
/// | repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) |
///
/// with \(\varepsilon^\sigma_A=\sum_B\gamma_{AB}\Delta q_B+\sigma W_A m_A\) and
/// \(W^\sigma_{\mu\nu}=\sum_{o\in\mathrm{occ}\,\sigma}\varepsilon^\sigma_o
/// C^\sigma_{\mu o}C^\sigma_{\nu o}\).
///
/// **The spin polarization sits in the Pulay slot — it does not vanish.**
/// \(E_{\mathrm{spin}}=\tfrac12\sum_A W_A m_A^2\) carries no *explicit*
/// geometry dependence (\(W_A\) is a constant atomic parameter and \(m_A\) is
/// held at its SCC value), but \(m_A\) depends on geometry through \(S\).
/// Stationarity of the SCC functional (\(\partial E/\partial P^\sigma=H^\sigma\),
/// \(C^{\sigma\mathsf T}SC^\sigma=I\)) converts that response into exactly the
/// \(\pm W_A m_A\) half of \(\varepsilon^\sigma_A\) multiplying
/// \(\partial S/\partial R\) in the table. Replacing \(\varepsilon^\sigma\) by
/// the charge-only shift breaks both \(F=-\nabla E\) and the virial for every
/// system whose spin shift varies across atoms. (It is *uniform* for
/// homonuclear O₂ — a uniform \(cS\) shift leaves the generalized eigenvectors
/// invariant — which is why that case cannot detect the omission.)
///
/// **Γ-PBC:** walks the same lattice images as `build_h0_s` /
/// `repulsive_energy`, not min-image. Self-images (\(a=a\), \(T\neq0\)) exert
/// zero nuclear force but contribute to the virial.
/// The molecular field [V/Å] and the atomic shift [eV] from GBSA or a +U
/// probe couple to Mulliken populations and enter the overlap derivative
/// for both spins.
template <class Density>
void analytic_forces_stress(int n_at, const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                            const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                            const cpu::Box& box, const internal::GammaLattice& gam, const std::vector<double>& dq,
                            const std::vector<double>& mspin, const std::vector<double>& spin_w_ev,
                            const linalg::RealMatrix& Wa, const linalg::RealMatrix& Wb, AccReal* fx, AccReal* fy,
                            AccReal* fz, bool want_forces, double* stress_voigt /* nullable, length 6 */,
                            const Density& Pa, const Density& Pb, const internal::ShellSpin* shells = nullptr,
                            const std::array<double, 3>& field = {}, const double* atomic_shift = nullptr);

/// Closed-form nuclear gradient for **multi-k** SCC-DFTB2 at fixed
/// Δq and fixed Bloch densities. F = −∇E [eV/Å].
///
/// Elstner et al., Phys. Rev. B **58**, 7260 (1998) Eq. (15) carried to k ≠ Γ
/// (Hourahine et al., J. Chem. Phys. **152**, 124101 (2020)). Substituting the
/// Bloch sum H⁰(k)_{μa,νb} = Σ_T e^{2πi κ·n_T} h_{μν}(R_b + T − R_a) into
/// E_band = Σ_k w_k Re Tr[P(k)H⁰(k)] and using P(k)† = P(k) collapses the band
/// energy onto **real** image-resolved blocks
///
///   P̃_ij(a,b,T) = Σ_k w_k Re[ P(k)_{i_a,j_b} e^{−2πi κ·n_T} ]
///
/// (and W̃ from W(k)), so each (a<b, T) pair contributes the *same* pair form
/// as the Γ path with 2P → P̃ and 2W → W̃. At Γ (one k, w = 1, κ = 0) this is
/// an identity, not an approximation.
///
/// **Reality of the k-sum.** P(−k) = conj P(k) for a real real-space
/// Hamiltonian and e^{−iθ(−k)} = conj e^{−iθ(k)}, so a ±k pair contributes
/// w·Re(·) exactly. With `time_reversal` folding, each non-self-paired entry
/// already stands for its conjugate partner — nothing is left to cancel. The
/// two cases where the imaginary part must vanish on its own are checked and
/// throw: an unfolded (full) mesh, and self-paired k (κ_d ∈ {0, ±½}).
///
/// Self-images (a = a + T, T ≠ 0) have bond T, independent of every nuclear
/// coordinate, hence zero force — but |T| scales with the cell, so they are
/// walked separately for the virial.
///
/// The k-mesh is defined in **fractional** coordinates, so an affine strain
/// leaves every κ (and every Bloch phase) untouched and enters only through
/// the image bonds: σ = −(1/Ω) Σ (∂E/∂d_α) d_β over the same terms.
///
/// @param res           Converged Bloch solution. An open shell also needs its
///                      α/β densities and m_A for the Pulay term.
/// @param time_reversal True when `res.kpts` is the ±k-folded mesh.
/// @param fx,fy,fz      Per-atom force accumulators [eV/Å]; F is **added**.
/// @param want_forces   Skip the force write (stress-only callers).
/// @param stress_voigt  Nullable strain derivatives scaled by −1/V [eV/Å³],
///                      ordered (xx,yy,zz,xy,xz,yz) with paired shear.
void analytic_forces_kmesh(const SccResult& res, const std::vector<const DftbElementRow*>& el,
                           const std::vector<int>& ao0, const int* type, const StorageReal* x, const StorageReal* y,
                           const StorageReal* z, const cpu::Box& box, const internal::GammaLattice& gam,
                           const std::vector<double>& spin_w_ev, bool time_reversal, AccReal* fx, AccReal* fy,
                           AccReal* fz, bool want_forces, double* stress_voigt /* nullable, length 6 */);

} // namespace ATV::cpu::semiempirical::internal::dftb2
