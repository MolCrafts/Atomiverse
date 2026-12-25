#pragma once

#include "atomiverse/cuda/device/compat/cuda_runtime.h"

namespace ATV::cuda::gpw::internal {

/// Device extrema in Hartree. A negative cbm_k means no empty band.
struct BandEdges {
    double vbm, cbm;
    int vbm_k, cbm_k, vbm_band, cbm_band;
};

/// Reduce sorted [spin][k][stride] levels in spin-major order on ties.
/// beta == 0 selects restricted orbitals. Each retained row must cover
/// its occupied bands. Optional device ranks[nk] further cap each row.
void band_edges(cudaStream_t stream, const double* levels, int nk, int stride,
                int bands, const int* ranks, int alpha, int beta,
                BandEdges* result);

/// Enqueue Gaussian broadening and the integral through *cutoff (Ha).
/// All pointers refer to caller-owned device storage. Sorted levels (Ha)
/// have shape [spins][nk][stride], capped at bands and optional positive ranks[nk].
/// weights has nk entries. An unordered window selects joint ±4 sigma padding.
/// energy and total have bins entries, channels has [2][bins] for UKS
/// (unused for RKS), and count receives the total followed by alpha and beta for UKS.
void gaussian_dos(cudaStream_t stream, const double* levels,
                  const double* weights, int spins, int nk, int stride,
                  int bands, const int* ranks, double sigma, int bins,
                  double emin, double emax, const double* cutoff,
                  double* energy, double* channels, double* total,
                  double* count);

} // namespace ATV::cuda::gpw::internal
