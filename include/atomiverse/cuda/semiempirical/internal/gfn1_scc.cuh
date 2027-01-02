/// @file cuda/semiempirical/internal/gfn1_scc.cuh
/// @brief GFN1 shell interactions on fixed geometry.
#pragma once
#include "atomiverse/cuda/semiempirical/internal/gfn1_shells.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>

namespace ATV::cuda::semiempirical::internal
{
// Gamma3 is per atom, negated for electron excess q. Matrices are symmetric.
class Gfn1Scc
{
  public:
    // Optional device array of F dot R [Eh] per atom, refreshed with the geometry.
    Gfn1Scc(int atoms, int orbitals, Gfn1Shells layout, const double* field_shift = nullptr);

#ifndef ATV_GPU_HIP
    // Form X = L^(-T) for S = L L^T without overwriting S. Both handles
    // use stream. batch is a device array containing the factor pointer.
    void orthogonalize(cusolverDnHandle_t solver, cublasHandle_t blas, const double* overlap, double* factor,
                       double** batch, double* x, int* info, int* error, cudaStream_t stream) const;
#endif

    // Build V [Eh] and H [Eh] from the mixed input q [e]. ao_shell
    // maps each AO to its zero-based shell. Preserve V for the gradient.
    void hamiltonian(const double* q, const double* gamma, const double* gamma3, const int* ao_shell,
                     const double* overlap, const double* h0, double* potential, double* h, cudaStream_t stream) const;

    // Use the accepted output q and P, independent of the mixed input.
    // Excludes pair repulsion and D3.
    // entropy is S/kB from Gfn1Filling, width is kBT [Eh].
    void electronic_energy(const double* q, const double* gamma, const double* gamma3, const double* density,
                           const double* h0, double width, const double* entropy, double* charges, double* internal_eh,
                           double* free_eh, cudaStream_t stream) const;

  private:
    Gfn1Shells layout_;
    int n_;
    const double* field_shift_;
};
} // namespace ATV::cuda::semiempirical::internal
