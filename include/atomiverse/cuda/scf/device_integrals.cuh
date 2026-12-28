/// @file cuda/scf/device_integrals.cuh
/// @brief GPU-native molecular integral kernels for s- and p-type Gaussians.
///
/// Wave 0–3: pure-s launchers (`launch_1e_integrals` / `launch_eri`) — one AO
/// per shell, F0 Boys only.
/// Wave 4: `launch_1e_integrals_sp` / `launch_eri_sp` — Cartesian s+p (l≤1)
/// via McMurchie–Davidson / Obara–Saika on device; matrices indexed by AO.
///
/// Validated against CPU native integrals.
#pragma once

namespace ATV::cuda::scf
{

namespace internal
{
struct EriPairOrder;
}
struct SCFWorkspace;
/// @brief Cartesian position operators from normalized device shells.
/// @param moments Three consecutive symmetric AO matrices [Bohr].
/// @param ws Live shell and AO maps.
/// @param offsets Primitive offsets with an end sentinel [device], or nullptr
/// for a uniform ws.n_prim primitives per shell.
/// @param stream Execution stream.
void launch_position_integrals(double* moments, const SCFWorkspace& ws, const int* offsets, void* stream);

/// @brief Launch fused 1e integral kernel for pure-s shells (1 AO / shell).
///
/// One thread per unique shell pair (i >= j). Fuses overlap, kinetic, and
/// nuclear attraction. Writes both (i,j) and (j,i) via symmetry.
///
/// @param S Output overlap [n_shells × n_shells, col-major, device].
/// @param T Output kinetic [device].
/// @param V Output nuclear attraction [device].
/// @param shell_alpha Exponents [n_shells × n_prim, device].
/// @param shell_coeff Normalized coefficients [n_shells × n_prim, device].
/// @param shell_centers Shell centers [n_shells × 3, device] (Bohr).
/// @param atom_Z Nuclear charges [natm, device].
/// @param atom_pos Atom positions [natm × 3, device] (Bohr).
/// @param n_shells Number of s shells (= n_AO).
/// @param n_prim Primitives per shell.
/// @param natm Number of atoms.
/// @param stream CUDA stream.
void launch_1e_integrals(double* S, double* T, double* V, const double* shell_alpha, const double* shell_coeff,
                         const double* shell_centers, const int* atom_Z, const double* atom_pos, int n_shells,
                         int n_prim, int natm, void* stream);

/// @brief Launch pure-s ERI kernel (full n_shells^4 tensor).
///
/// @param ERI Output tensor [n_shells^4, col-major, device].
/// @param shell_alpha Exponents [n_shells × n_prim, device].
/// @param shell_coeff Normalized coefficients [n_shells × n_prim, device].
/// @param shell_centers Shell centers [n_shells × 3, device] (Bohr).
/// @param n_shells Number of s shells.
/// @param n_prim Primitives per shell.
/// @param stream CUDA stream.
void launch_eri(double* ERI, const double* shell_alpha, const double* shell_coeff, const double* shell_centers,
                int n_shells, int n_prim, void* stream);

/// @brief Fused 1e integrals for s+p shells (l ≤ 1), AO-indexed matrices.
///
/// One thread per unique AO pair (μ ≥ ν). Shell angular momentum and AO
/// mapping come from `shell_L` / `shell_ao_start` / `ao_shell` / `ao_cart`.
///
/// @param S,T,V Output [n_ao × n_ao, col-major, device].
/// @param shell_alpha [n_shells × n_prim], phys-normed coeffs in shell_coeff.
/// @param shell_centers [n_shells × 3] Bohr.
/// @param shell_L Angular momentum per shell (0 or 1) [n_shells].
/// @param shell_ao_start First AO index of each shell [n_shells].
/// @param ao_shell Shell index for each AO [n_ao].
/// @param ao_cart Cartesian component within shell (0 for s; 0=x,1=y,2=z for p).
/// @param atom_Z [natm], atom_pos [natm×3] Bohr.
/// @param n_shells Shell count, n_ao AO count, n_prim primitives/shell, natm.
/// @param stream CUDA stream.
void launch_1e_integrals_sp(double* S, double* T, double* V, const double* shell_alpha, const double* shell_coeff,
                            const double* shell_centers, const int* shell_L, const int* shell_ao_start,
                            const int* ao_shell, const int* ao_cart, const int* atom_Z, const double* atom_pos,
                            int n_shells, int n_ao, int n_prim, int natm, void* stream);

/// @brief Normalize raw MINAO contraction coefficients entirely on device.
/// @param alpha,coefficient Concatenated primitive tables; coefficients in/out.
/// @param offset Primitive ranges [n_contractions+1], angular s/p per contraction.
/// @param bad Nonzero control flag on an invalid self-overlap.
void launch_normalize_minao_sp(const double* alpha, double* coefficient, const int* offset, const int* angular,
                               int n_contractions, int* bad, void* stream);

/// @brief Rectangular target--MINAO overlap B[mu,j], col-major [n_ao,n_minao].
/// Target uses the live s/p workspace, MINAO uses variable-length contractions
/// with offsets and atom owners. Positions are device Bohr; no host geometry.
void launch_overlap_minao_sp(double* B, const double* target_alpha, const double* target_coefficient,
                             const double* target_centers, const int* target_angular, const int* target_ao_shell,
                             const int* target_ao_cart, int n_ao, int target_n_prim, const double* minao_alpha,
                             const double* minao_coefficient, const int* minao_offset, const int* minao_angular,
                             const int* minao_atom, const int* minao_ao_shell, const int* minao_ao_cart, int n_minao,
                             const double* atom_pos, void* stream);

/// @brief ERI for s+p shells (l ≤ 1), AO-indexed n_ao^4 tensor.
///
/// One thread per AO quartet (μν|λσ). Uses McMurchie–Davidson for l ≤ 1
/// (hand E-tables, Boys F_m up to m=4 for (pp|pp)).
///
/// @param ERI [n_ao^4, col-major]: ERI[μ + ν*n + λ*n² + σ*n³].
/// @param order Pair buffers reserved during outer setup.
/// @param stream CUDA stream.
void launch_eri_sp(internal::EriPairOrder& order, double* ERI, const double* shell_alpha, const double* shell_coeff,
                   const double* shell_centers, const int* shell_L, const int* shell_ao_start, const int* ao_shell,
                   const int* ao_cart, int n_shells, int n_ao, int n_prim, void* stream);

/// @brief Device Boys function F_0(x) host-side validation wrapper.
void launch_boys_f0_test(const double* d_x, double* d_out, int n, void* stream);

} // namespace ATV::cuda::scf
