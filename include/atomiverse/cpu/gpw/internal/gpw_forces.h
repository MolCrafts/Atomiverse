/// @file cpu/gpw/internal/gpw_forces.h
/// @brief Analytic ionic forces for the GPW SCF (Γ RKS/UKS; k-point RKS/UKS).
///
/// One gradient pass after a converged SCF. At the SCF stationary point
/// the force on atom A is
///
///   F_A = -Σ_μν P_μν d(T+V_pp+V_grid)_μν/dR_A
///         + Σ_μν W_μν dS_μν/dR_A
///         + ∫ V_es(r) ∂n_c^A(r)/∂R_A dr,
///
/// with the energy-weighted density matrix
/// \(W = \sum_i f_i \varepsilon_i c_{\mu i} c_{\nu i}^*\) (closed shell
/// \(f_i=2\) fixed, or fractional under metallic smear; UKS \(f_i=1\) fixed or
/// fractional spinor occupations). All AO-derivative terms use the Gaussian
/// center-derivative identity ∂φ_a/∂A_x = 2α φ_{a+1_x} − a_x φ_{a−1_x}, so they
/// reuse the existing overlap / kinetic / GTH / collocation kernels with
/// raised/lowered Cartesian powers. The GTH operator-center derivative is
/// obtained from the basis derivatives via translational invariance
/// (∂_C = −(∂_μ + ∂_ν)). The grid term holds the converged effective potential
/// V_eff fixed (Hellmann–Feynman for the density); UKS uses spin-resolved
/// \(V_\mathrm{eff}^{\alpha/\beta}\) matching the SCF. V_es held fixed likewise
/// for the moving Gaussian ionic core n_c^A.
///
/// On a Monkhorst–Pack / explicit k mesh the assembly is k-summed with
/// Bloch-phased complex matrices and complex χ^k (see `internal/kpoints.h`);
/// fixed occupations rebuild \(P_k^\sigma\) / \(W_k^\sigma\) from
/// `GpwResult::C_occ_k` (and β); metallic free-energy forces use full
/// `C_k` + fractional `f_k` (and β) so \(P,W\) match the Mermin SCF.
///
/// Dudarev DFT+U (`cfg.plus_u`): the Mulliken occupation depends on geometry
/// through the overlap, so the +U energy contributes an occupation-matrix
/// force term \(dE_U/dR=\sum_k w_k\,\mathrm{Re\,Tr}[M_k\,dS_k]\) with
/// \(M_k^\sigma=\tfrac12(\hat V^\sigma P_k^\sigma+P_k^\sigma\hat V^\sigma)\).
/// It is folded as \(W\leftarrow W-M\) into the Pulay contraction on Γ and
/// multi-k alike (`internal/dft_plus_u.h`, `subtract_dftu_pulay[_k]`).
///
/// Reference: VandeVondele, Krack, Mohamed, Parrinello, Chassaing, Hutter,
/// Comput. Phys. Commun. 167, 103 (2005).
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/gpw/gpw.h" // GpwDft, internal::GpwAtom

namespace ATV::cpu::gpw::internal
{

/// @brief Center derivative of one contracted Gaussian along axis k.
GridBasisFunction deriv_bf(const GridBasisFunction& bf, int k);

/// @brief The atoms with a pseudopotential matrix, in atom order.
/// @param atoms Geometry.
/// @param analytic_loc Whether the local part is a matrix and not on the grid.
/// @return Pointers into @p atoms.
std::vector<const GpwAtom*> vpp_centers(const std::vector<GpwAtom>& atoms, bool analytic_loc);

/// @brief ⟨a|V|b⟩ of the pseudopotentials at Γ, summed over the images of b.
/// @param a Bra.
/// @param b Ket.
/// @param centers Atoms of the pseudopotentials; each one counts at its image
///        nearest to the center of the product.
/// @param L Cell edges [Bohr].
/// @param m Image counts per axis.
/// @param reach Largest distance of the two functions [Bohr].
/// @param with_local Include the analytic local part. It must stay out when
///        the grid holds it, or it counts twice.
/// @param with_nonlocal Include the projectors.
/// @return Matrix element [Hartree].
double vpp_images(const GridBasisFunction& a, const GridBasisFunction& b, const std::vector<const GpwAtom*>& centers,
                  const double L[3], const int m[3], double reach, bool with_local, bool with_nonlocal = true);

/// @brief Pulay density for Γ forces and stress from the final raw KS solve.
/// @param C Canonical AO coefficients, one orbital per column.
/// @param eps Orbital energies [Ha].
/// @param n_occ Number of occupied columns in this channel.
/// @param occ Electrons per occupied orbital (2 for RKS, 1 per UKS spin).
/// @return Energy-weighted AO density [Ha], zero for an empty channel.
linalg::RealMatrix energy_weighted_gamma(const linalg::RealMatrix& C, const std::vector<double>& eps, int n_occ,
                                         double occ);

/// @brief Analytic forces from a **converged** `GpwResult` (no second SCF).
///
/// Builds the energy-weighted density and assembles the Pulay (W·dS),
/// core-Hamiltonian (P·dT, P·dV_pp), grid (P·dV_grid against the converged
/// V_eff) and ionic-core Hellmann–Feynman (∫V_es ∂n_c) terms. Covers Γ and
/// multi-k RKS/UKS; under metallic smearing these are free-energy forces
/// (\(F=-\partial F_{\mathrm{Mermin}}/\partial R\) via fractional \(P_k,W_k\)).
/// Forces match the density that produced `scf.energy_ha`.
///
/// @param atoms Geometry + basis/PP [Bohr].
/// @param cfg   Grid / XC / occupations (must match the SCF that produced `scf`).
/// @param scf   Converged result (`converged` required; UKS needs β blocks).
/// @return Forces [Hartree/Bohr], one xyz triple per atom.
/// @throws std::runtime_error if `!scf.converged` or UKS β state is missing.
std::vector<std::array<double, 3>> gpw_forces_from_scf(const GpwGeometry& geometry, const GpwDft& cfg,
                                                       const GpwResult& scf, const GpwWorkspace& workspace);

/// @brief Analytic ionic forces at a **fixed** electronic state (no SCF).
/// Geometry describes this assembly. Matching electronic state and workspace
/// may be supplied together to reuse its potentials. P (both spin matrices
/// for UKS) must refer to that state. XL shadow densities pass geometry only.
///
/// Car–Parrinello path: nuclei feel \(-\partial E/\partial R\) at the current
/// density. Closed-shell RKS: \(P = 2 C C^\top\),
/// \(W = 2\,C\,(C^\top H C)\,C^\top\). Collinear UKS: pass spin-resolved
/// \(P_\alpha, C_\alpha, H_\alpha\) and \(P_\beta, C_\beta, H_\beta\) via the
/// overload; \(W = W_\alpha + W_\beta\) with occupancy-1 spin channels.
/// Same force assembly as `gpw_forces_from_scf`.
///
/// @param atoms Geometry + basis/PP [Bohr].
/// @param cfg   Grid / XC / electrostatics (same functional as the energy).
/// @param P     Closed-shell AO density [e], nb × nb.
/// @param C_occ Occupied MO coefficients, nb × n_occ (S-orthonormal).
/// @param H     KS matrix at this density [Hartree], nb × nb.
/// @return Forces [Hartree/Bohr], one xyz triple per atom.
/// @throws std::invalid_argument when `cfg.is_uks()` (use the UKS overload).
std::vector<std::array<double, 3>> gpw_forces_at_density(const GpwGeometry& geometry, const GpwDft& cfg,
                                                         const linalg::RealMatrix& P, const linalg::RealMatrix& C_occ,
                                                         const linalg::RealMatrix& H,
                                                         const GpwResult* matching_density = nullptr,
                                                         const GpwWorkspace* workspace = nullptr);

/// @brief Fixed-density analytic forces for collinear Γ-UKS (CPMD path).
///
/// \(W_\sigma = C_\sigma (C_\sigma^\top H_\sigma C_\sigma) C_\sigma^\top\),
/// total \(W = W_\alpha + W_\beta\); assembly uses dual \(V_{\mathrm{eff}}^\sigma\).
///
/// @param atoms Geometry + basis/PP [Bohr].
/// @param cfg   Grid / XC / occupations (`is_uks()` required).
/// @param P_a   α AO density [e], nb × nb.
/// @param C_a   α occupied coefficients, nb × n_alpha (S-orthonormal).
/// @param H_a   α KS matrix [Hartree], nb × nb.
/// @param P_b   β AO density [e], nb × nb.
/// @param C_b   β occupied coefficients, nb × n_beta (S-orthonormal; empty ok if n_beta=0).
/// @param H_b   β KS matrix [Hartree], nb × nb.
/// @return Forces [Hartree/Bohr], one xyz triple per atom.
std::vector<std::array<double, 3>> gpw_forces_at_density(const GpwGeometry& geometry, const GpwDft& cfg,
                                                         const linalg::RealMatrix& P_a, const linalg::RealMatrix& C_a,
                                                         const linalg::RealMatrix& H_a, const linalg::RealMatrix& P_b,
                                                         const linalg::RealMatrix& C_b, const linalg::RealMatrix& H_b,
                                                         const GpwResult* matching_density = nullptr,
                                                         const GpwWorkspace* workspace = nullptr);

} // namespace ATV::cpu::gpw::internal
