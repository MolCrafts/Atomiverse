/// @file cuda/semiempirical/internal/gfn1_scc.cuh
/// @brief Restricted GFN1 shell interactions on fixed H/C/N/O geometry.
#pragma once
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>

namespace ATV::cuda::semiempirical::internal {
// Gamma3 is per atom,
// already negated from xtb for electron excess q. All matrices are symmetric.
class Gfn1Scc {
  public:
    Gfn1Scc(int atoms, int orbitals, IpeaShells ipea = {});

#ifndef ATV_GPU_HIP
    // Form X = L^(-T) for S = L L^T without overwriting S. Both handles
    // use stream. batch is a device array containing the factor pointer.
    void orthogonalize(cusolverDnHandle_t solver, cublasHandle_t blas,
                       const double* overlap, double* factor, double** batch,
                       double* x, int* info, int* error,
                       cudaStream_t stream) const;
#endif

    // Build V [Eh] and H [Eh] from the mixed input q [e]. ao_shell
    // maps each AO to its zero-based shell. Preserve V for the gradient.
    void hamiltonian(const double* q, const double* gamma, const double* gamma3,
                     const int* ao_shell, const double* overlap,
                     const double* h0, double* potential, double* h,
                     cudaStream_t stream) const;

    // Use the accepted output q and P, independent of the mixed input.
    // Excludes pair repulsion and D3.
    // entropy is S/kB from Gfn1Filling, width is kBT [Eh].
    void electronic_energy(const double* q, const double* gamma,
                           const double* gamma3, const double* density,
                           const double* h0, double width,
                           const double* entropy, double* charges,
                           double* internal_eh, double* free_eh,
                           cudaStream_t stream) const;

  private:
    IpeaShells ipea_;
    int shells_, n_;
};
} // namespace ATV::cuda::semiempirical::internal
