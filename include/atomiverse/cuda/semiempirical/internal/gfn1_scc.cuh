/// @file cuda/semiempirical/internal/gfn1_scc.cuh
/// @brief Restricted GFN1 shell interactions on fixed H/C/N/O geometry.
#pragma once
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::semiempirical::internal {
// Each supported atom has two consecutive shells. Gamma3 is per atom,
// already negated from xtb for electron excess q. All matrices are symmetric.
class Gfn1Scc {
  public:
    Gfn1Scc(int atoms, int orbitals);

    // Build V [Eh] and H [Eh] from the mixed input q [e]. ao_shell
    // maps each AO to its zero-based shell. Preserve V for the gradient.
    void hamiltonian(const double* q, const double* gamma, const double* gamma3,
                     const int* ao_shell, const double* overlap,
                     const double* h0, double* potential, double* h,
                     cudaStream_t stream) const;

    // Use the accepted output q and P, independent of the mixed input.
    // scratch has orbitals entries. Excludes pair repulsion and D3.
    // entropy is S/kB from Gfn1Filling, width is kBT [Eh].
    void electronic_energy(const double* q, const double* gamma,
                           const double* gamma3, const double* density,
                           const double* h0, double width,
                           const double* entropy, double* scratch,
                           double* charges, double* internal_eh,
                           double* free_eh, cudaStream_t stream) const;

  private:
    int shells_, n_;
};
} // namespace ATV::cuda::semiempirical::internal
