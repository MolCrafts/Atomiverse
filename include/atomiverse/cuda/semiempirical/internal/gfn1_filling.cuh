/// @file cuda/semiempirical/internal/gfn1_filling.cuh
/// @brief Shared-orbital GFN1 filling over caller-owned device storage.
#pragma once
#include <atomiverse/cuda/device/compat/cublas_v2.h>

namespace ATV::cuda::semiempirical::internal
{
class Gfn1Filling
{
  public:
    Gfn1Filling(int n, int pairs, double kelvin, int unpaired = 0);

    ~Gfn1Filling();
    Gfn1Filling(const Gfn1Filling&) = delete;
    Gfn1Filling& operator=(const Gfn1Filling&) = delete;

    // Thermal width [Eh] for the entropy correction.
    [[nodiscard]] double width() const { return width_; }
    [[nodiscard]] bool open_shell() const { return unpaired_ > 0; }

    // Sorted spectrum [Eh]. Writes spin-summed occupations and S/kB.
    // A nonfinite entropy signals invalid spectrum or failed electron count.
    void fill(const double* spectrum, double* occ, double* entropy, cudaStream_t stream) const;

    // Available after thermal open-shell filling until the next call.
    [[nodiscard]] const double* alpha() const { return moments_ + 3; }
    [[nodiscard]] const double* beta() const { return alpha() + n_; }

    // Alpha minus beta occupations of the last filling.
    void spin(double* result, cudaStream_t stream) const;

    // Column-major n by n matrices. Supply the accepted spectrum for W,
    // nullptr for P. The handle uses host scalars and the same stream.
    void density(cublasHandle_t blas, const double* coefficients, const double* occ, const double* spectrum,
                 double* scratch, double* result, cudaStream_t stream) const;

    // offsets has shells+1 AO boundaries, ending at n. Output is electron
    // excess per shell, in the sign convention of the CPU SCC mixer.
    void excess(int shells, const int* offsets, const double* neutral, const double* density, const double* overlap,
                double* result, cudaStream_t stream) const;

  private:
    int n_, pairs_, unpaired_;
    double width_;
    int blocks_;
    double* moments_ = nullptr;
};
} // namespace ATV::cuda::semiempirical::internal
