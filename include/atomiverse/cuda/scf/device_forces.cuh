/// @file cuda/scf/device_forces.cuh
/// @brief Analytic nuclear forces of RHF and UHF over s- and p-type Gaussians
///        on the device, and the energy-weighted densities they contract.
///
/// The energy integrals are in device_integrals.cuh.
#pragma once

namespace ATV::cuda::scf
{

/// @brief Pure-s RHF analytic nuclear forces on device (Wave 5 foothold).
///
/// Assembles
///   ∂E/∂R = Tr[P ∂Hcore/∂R] − Tr[W ∂S/∂R] + ∂E₂ₑ/∂R + ∂V_nuc/∂R
/// with angular-momentum raising on s primitives (raises to p; uses the same
/// MD/OS device primitives as Wave 4). Output forces are **−∂E/∂R** in eV/Å.
///
/// Scope: every shell must be s (l = 0); `n_ao == n_shells`. Prefer
/// `launch_rhf_forces_sp` for mixed s/p (and pure-s when AO maps are live).
///
/// @param fx,fy,fz Force columns [natm], device, eV/Å (overwritten).
/// @param P Density [n_ao×n_ao, col-major], device (RHF factor-2 total).
/// @param W Energy-weighted density [n_ao×n_ao], device:
///        W = 2 Σ_{i=0}^{n_occ−1} ε_i C_{μi} C_{νi}.
/// @param shell_alpha,shell_coeff Phys-normed contraction [n_shells×n_prim].
/// @param shell_centers [n_shells×3] Bohr.
/// @param shell_atom Atom index owning each shell [n_shells].
/// @param atom_Z [natm], atom_pos [natm×3] Bohr.
/// @param n_ao AO count (= n_shells for pure-s).
/// @param n_prim Primitives per shell.
/// @param natm Atom count.
/// @param stream CUDA stream.
void launch_rhf_forces_pure_s(double* fx, double* fy, double* fz, const double* P, const double* W,
                              const double* shell_alpha, const double* shell_coeff, const double* shell_centers,
                              const int* shell_atom, const int* atom_Z, const double* atom_pos, int n_ao, int n_prim,
                              int natm, void* stream);

/// @brief s+p (l ≤ 1) RHF analytic nuclear forces on device (Wave 6).
///
/// Same energy assembly as pure-s, with full raise/lower on Cartesian
/// components (p → d raise). Ends the host force fallback for STO-3G H…O.
/// Output forces are **−∂E/∂R** in eV/Å.
///
/// @param shell_L Angular momentum per shell (0 or 1) [n_shells].
/// @param ao_shell Shell index for each AO [n_ao].
/// @param ao_cart Cartesian component within shell [n_ao].
void launch_rhf_forces_sp(double* fx, double* fy, double* fz, const double* P, const double* W,
                          const double* shell_alpha, const double* shell_coeff, const double* shell_centers,
                          const int* shell_atom, const int* shell_L, const int* ao_shell, const int* ao_cart,
                          const int* atom_Z, const double* atom_pos, int n_ao, int n_prim, int natm, void* stream);

/// @brief Build W = 2 Σ_i ε_i C[:,i] C[:,i]ᵀ for i < n_occ (col-major).
void launch_build_W_rhf(double* W, const double* C, const double* eig, int n_ao, int n_occ, void* stream);

/// @brief Build W^σ = Σ_i ε_i C[:,i] C[:,i]ᵀ (occupation 1).
void launch_build_W_uhf(double* W, const double* C, const double* eig, int n_ao, int n_occ, void* stream);

/// @brief s+p UHF analytic forces. Ptot = Pα+Pβ, Wtot = Wα+Wβ.
///
/// 2e prefactor:
///   ½ Ptot_ij Ptot_kl − ½ (Pα_ik Pα_jl + Pβ_ik Pβ_jl)
/// on ∂(ij|kl)/∂R. Output is −∂E/∂R [eV/Å].
void launch_uhf_forces_sp(double* fx, double* fy, double* fz, const double* Ptot, const double* Wtot, const double* Pa,
                          const double* Pb, const double* shell_alpha, const double* shell_coeff,
                          const double* shell_centers, const int* shell_atom, const int* shell_L, const int* ao_shell,
                          const int* ao_cart, const int* atom_Z, const double* atom_pos, int n_ao, int n_prim, int natm,
                          void* stream);

} // namespace ATV::cuda::scf
