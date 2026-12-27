/// @file cpu/planewave/internal/pw_subspace.h
/// @brief Host-side Davidson subspace utilities (real spherical harmonics,
///        small dense Jacobi eigensolver, subspace initialization) shared
///        by the CPU and CUDA plane-wave band solvers.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include <complex>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

/// @brief Number of m components for angular momentum l.
inline int n_m_for_l(int l) { return 2 * l + 1; }

/// @brief Real spherical harmonics Y_lm(Ĝ) for l ≤ 3 (projector_harmonics.h).
/// @param x,y,z Cartesian components of G. @param r |G|.
/// @param l Angular momentum, 0..3; any other l throws.
/// @param out Array of size 2l+1 (m = -l..l).
void compute_ylm(AccReal x, AccReal y, AccReal z, AccReal r, int l,
                 AccReal* out);

/// @brief Cyclic Jacobi eigensolver for small dense symmetric matrices.
///
/// Destroys `A`; eigenpairs are returned sorted ascending — both band
/// solvers take the first n_bands columns as the occupied bands.
void jacobi_eigh(int n, AccReal* A, AccReal* eig, AccReal* vecs,
                 int max_sweep = 20);

/// @brief Cyclic Jacobi eigensolver for small dense complex Hermitian
///        matrices (phase-rotated 2x2 real rotations).
///
/// Same contract as `jacobi_eigh`: destroys `A` (row-major n x n),
/// eigenvalues ascending in `eig`, eigenvector k in column k of `vecs`
/// (`vecs[i * n + k]`). Needed by the Davidson subspace step: at any
/// k-point that is not time-reversal invariant the subspace Hamiltonian
/// \(\langle v_\mu|H|v_\nu\rangle\) is genuinely complex, and truncating
/// it to its real part corrupts the Ritz vectors at first order.
void jacobi_eigh_hermitian(int n, std::complex<AccReal>* A, AccReal* eig,
                           std::complex<AccReal>* vecs, int max_sweep = 30);

/// @brief Reorthogonalize new columns against an orthonormal prefix.
/// @param sub_vectors Contiguous columns of Fourier coefficients.
/// @param ng Number of modes per column.
/// @param kept Number of independent prefix columns.
/// @param n_sub Total number of input columns.
/// @param overlaps Reusable real or interleaved complex projection storage.
/// @param real_bloch All columns obey the same conjugate reflection.
/// @param min_norm2 Drop projected columns below this squared norm.
/// @param dropped If supplied, append the original indices of rejected columns.
/// @return Rank after compacting independent directions in place.
int orthonormalize(std::vector<std::complex<AccReal>>& sub_vectors, int ng,
                   int kept, int n_sub, std::vector<double>& overlaps,
                   bool real_bloch = false, AccReal min_norm2 = 1e-12,
                   std::vector<int>* dropped = nullptr);

/// @brief Build the initial Davidson subspace for the current k-point.
///
/// Uses atomic wavefunctions (QE startingwfc='atomic+random') when the
/// workspace provides enough of them, otherwise the lowest-T(G) plane
/// waves. Shape-matched incoming orbitals supplement this seed pool; the
/// joint pool is orthogonalized so a warm occupied subspace cannot hide
/// lower roots. `sub_vectors` is resized to n_sub × ws.n_g (row-major).
///
/// @param scratch Reusable projection storage for iterative solves.
/// @param partner Optional conjugate indices for real Bloch seed noise.
/// @return n_sub, the number of initial subspace vectors.
int init_subspace(const GVectorList& modes, AtomicOrbitalView orbitals,
                  std::span<const Vec3> positions,
                  const xt::xarray<std::complex<AccReal>>& trial, int n_bands,
                  std::vector<std::complex<AccReal>>& sub_vectors,
                  std::vector<std::complex<AccReal>>* seeds = nullptr,
                  std::span<const int> partner = {},
                  std::vector<double>* scratch = nullptr);

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
