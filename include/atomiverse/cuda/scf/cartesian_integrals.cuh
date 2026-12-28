/// @file cuda/scf/cartesian_integrals.cuh
/// @brief Integrals over Cartesian Gaussian shells up to l = 3 with ragged
///        contractions, on the device.
#pragma once

namespace ATV::cuda::scf
{

/// @brief Fused 1e integrals for Cartesian shells with l ≤ 3.
///
/// Ragged contractions: primitive `p` of shell `s` is
/// `prim_alpha[shell_prim_off[s] + p]`. Coefficients are physically
/// normalized. One thread per unique AO pair. l ≥ 4 is not evaluated
/// (the host must throw `launch_eri_g` before this launch).
///
/// @param S,T,V Output [n_ao × n_ao, col-major, device].
/// @param prim_alpha,prim_coeff Flat primitive list [device].
/// @param shell_nprim,shell_prim_off Per-shell contraction [n_shells].
/// @param shell_centers [n_shells × 3] Bohr.
/// @param shell_L Angular momentum per shell (0..3).
/// @param ao_shell,ao_cart AO → shell and Cartesian component.
/// @param atom_Z,atom_pos Nuclei [natm], positions in Bohr.
/// @param n_ao AO count. @param natm Atom count.
/// @param max_l Highest shell angular momentum in the molecule.
/// @param stream CUDA stream.
void launch_1e_integrals_lgt1(double* S, double* T, double* V, const double* prim_alpha, const double* prim_coeff,
                              const int* shell_nprim, const int* shell_prim_off, const double* shell_centers,
                              const int* shell_L, const int* ao_shell, const int* ao_cart, const int* atom_Z,
                              const double* atom_pos, int n_ao, int natm, int max_l, void* stream);

/// @brief Cartesian ERI tensor for shells with l ≤ 3 (ragged n_prim).
///
/// Writes the full n_ao^4 tensor consumed by the RHF G build (J − ½K). Shell
/// quartets with every l ≤ 2 use the l ≤ 2 McMurchie–Davidson kernels. Quartets
/// that touch l = 3 use the same recurrence with a stable Boys function.
/// @param ERI [n_ao^4, col-major] device.
/// @param shell_ao_start First AO of each shell [n_shells].
/// @param n_shells Shell count. @param n_ao AO count.
/// @param max_l Highest shell angular momentum in the molecule.
/// @param stream CUDA stream.
/// @throws std::invalid_argument when `n_shells` > 256.
void launch_eri_lgt1(double* ERI, const double* prim_alpha, const double* prim_coeff, const int* shell_nprim,
                     const int* shell_prim_off, const double* shell_centers, const int* shell_L,
                     const int* shell_ao_start, int n_shells, int n_ao, int max_l, void* stream);

} // namespace ATV::cuda::scf
