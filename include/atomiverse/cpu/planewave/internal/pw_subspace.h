/// @file cpu/planewave/internal/pw_subspace.h
/// @brief Host-side Davidson subspace utilities (real spherical harmonics,
///        orthonormalization, subspace initialization) shared
///        by the CPU and CUDA plane-wave band solvers.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include <complex>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// @brief Number of m components for angular momentum l.
inline int n_m_for_l(int l) { return 2 * l + 1; }

/// @brief Real spherical harmonics Y_lm(Ĝ) for l ≤ 3 (projector_harmonics.h).
/// @param x,y,z Cartesian components of G. @param r |G|.
/// @param l Angular momentum, 0..3; any other l throws.
/// @param out Array of size 2l+1 (m = -l..l).
void compute_ylm(AccReal x, AccReal y, AccReal z, AccReal r, int l, AccReal* out);

/// Fill a zeroed column with i^l Y_lm(q̂) χ(q) exp(-iq·R), q = k+G.
/// The component index is m+l. No Davidson perturbation is added.
void fill_atomic_orbital(const GVectorList& modes, std::span<const AccReal> chi_G, int l, int m, const Vec3& position,
                         std::span<std::complex<AccReal>> column);

/// @brief Reorthogonalize new columns against an orthonormal prefix.
/// @param sub_vectors Contiguous columns of Fourier coefficients.
/// @param ng Number of modes per column.
/// @param kept Number of independent prefix columns.
/// @param n_sub Total number of input columns.
/// @param overlaps Reusable real or interleaved complex projection storage.
/// @param real_bloch All columns obey the same conjugate reflection.
/// @param min_norm2 Drop projected columns below this squared norm.
/// @param dropped If supplied, append the original indices of rejected columns.
/// @param metric Optional S times each input column, updated alongside it.
/// @param projected Optional B† times each input column, updated alongside it.
/// @return Rank after compacting independent directions in place.
int orthonormalize(std::vector<std::complex<AccReal>>& sub_vectors, int ng, int kept, int n_sub,
                   std::vector<double>& overlaps, bool real_bloch = false, AccReal min_norm2 = 1e-12,
                   std::vector<int>* dropped = nullptr, std::span<std::complex<AccReal>> metric = {},
                   std::span<std::complex<AccReal>> projected = {});

/// @brief Build the initial Davidson subspace for the current k-point.
///
/// Uses atomic wavefunctions (atomic orbitals plus noise) when the workspace
/// provides enough of them, otherwise the lowest-T(G) plane waves.
/// Shape-matched incoming orbitals supplement this seed pool; the joint pool is
/// orthogonalized so a warm occupied subspace cannot hide lower roots.
/// `sub_vectors` is resized to n_sub × ws.n_g (row-major).
///
/// @param scratch Reusable projection storage for iterative solves.
/// @param partner Optional conjugate indices for real Bloch seed noise.
/// @return n_sub, the number of initial subspace vectors.
int init_subspace(const GVectorList& modes, AtomicOrbitalView orbitals, std::span<const Vec3> positions,
                  const xt::xarray<std::complex<AccReal>>& trial, int n_bands,
                  std::vector<std::complex<AccReal>>& sub_vectors, std::vector<std::complex<AccReal>>* seeds = nullptr,
                  std::span<const int> partner = {}, std::vector<double>* scratch = nullptr);

} // namespace ATV::cpu::pw::internal
