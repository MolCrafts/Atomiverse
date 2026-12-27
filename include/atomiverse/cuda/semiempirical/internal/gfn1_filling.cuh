/// @file cuda/semiempirical/internal/gfn1_filling.cuh
/// @brief Restricted molecular GFN1 filling over caller-owned device storage.
#pragma once
#include <atomiverse/cuda/device/compat/cublas_v2.h>

namespace ATV::cuda::semiempirical::internal {
class Gfn1Filling {
  public:
    Gfn1Filling(int orbitals, int pairs, double kelvin);

    ~Gfn1Filling();
    Gfn1Filling(const Gfn1Filling&) = delete;
    Gfn1Filling& operator=(const Gfn1Filling&) = delete;

    // Sorted spectrum [Eh]. Writes spin-summed occupations and S/kB.
    // A nonfinite entropy signals invalid spectrum or failed electron count.
    void fill(const double* spectrum, double* occ, double* entropy,
              cudaStream_t stream) const;

    // Column-major n by n matrices. Supply the accepted spectrum for W,
    // nullptr for P. The handle uses host scalars and the same stream.
    void density(cublasHandle_t blas, const double* coefficients,
                 const double* occ, const double* spectrum, double* scratch,
                 double* result, cudaStream_t stream) const;

    // offsets has shells+1 AO boundaries, ending at n. Output is electron
    // excess per shell, in the sign convention of the CPU SCC mixer.
    void excess(int shells, const int* offsets, const double* neutral,
                const double* density, const double* overlap, double* result,
                cudaStream_t stream) const;

  private:
    int n_, pairs_;
    double width_;
    int blocks_;
    double* moments_ = nullptr;
};
} // namespace ATV::cuda::semiempirical::internal
