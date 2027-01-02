/// @file cuda/semiempirical/internal/gfn1_spin_response.cuh
/// @brief Fixed-spin derivative of shell populations on a common spatial spectrum.
#pragma once

#include "atomiverse/cuda/semiempirical/internal/gfn1_shells.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <thrust/device_vector.h>

namespace ATV::cuda::semiempirical::internal
{
class Gfn1SpinResponse
{
  public:
    static constexpr int max_orbitals = 512;
    ~Gfn1SpinResponse() = default;
    Gfn1SpinResponse(const Gfn1SpinResponse&) = delete;
    Gfn1SpinResponse& operator=(const Gfn1SpinResponse&) = delete;
    Gfn1SpinResponse(int orbitals, Gfn1Shells layout, double width);

    // Lower triangle of -dN/dV [1/Eh]. C and SC have orbitals in columns.
    // Each spin array holds n one-spin occupations on those same columns.
    const double* susceptibility(cublasHandle_t blas, cudaStream_t stream, const int* offsets, const double* c,
                                 const double* sc, const double* eps, const double* alpha, const double* beta);

    // Solve (I - dN/dV dV/dq) dq = N(q) - q using the last susceptibility.
    // Both charge arrays use electron excess. LU status stays on the device.
    void solve(cublasHandle_t blas, cudaStream_t stream, const double* gamma, const double* cubic, const double* q,
               const double* out);
    // Fill the right hand side for one step using the preceding LU factors.
    [[nodiscard]] double* rhs() { return step_.data().get(); }
    void apply(cublasHandle_t blas, cudaStream_t stream);
    // Second-order shell response along the Newton direction.
    void correct(cublasHandle_t blas, cudaStream_t stream, const int* offsets, const int* shell, const double* cubic,
                 const double* c, const double* sc, const double* eps, const double* alpha, const double* beta);
    [[nodiscard]] const double* step() const { return step_.data().get(); }
    [[nodiscard]] const int* status() const { return status_.data().get(); }

  private:
    void backsolve(cublasHandle_t blas, int rhs);
    int n_, m_;
    Gfn1Shells layout_;
    double width_;
    thrust::device_vector<double> transitions_, negative_chi_, potential_, jacobian_, step_, correction_, work_;
    thrust::device_vector<int> pivots_, status_;
    thrust::device_vector<double*> system_;
};
} // namespace ATV::cuda::semiempirical::internal
