/// @file cuda/semiempirical/gfn1_orbitals.cu
/// @brief GFN1 orbital transformation and accepted occupations.
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "gfn1_workspace.cuh"
#include <cmath>
#include <limits>

namespace ATV::cuda::semiempirical
{
namespace
{
using gfn1::System;
__global__ void identity(int n, double* x, const int* info, int* error)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i && *info)
        atomicCAS(error, 0, -2);
    if (i < n * n)
        x[i] = static_cast<double>(i % (n + 1) == 0);
}

__global__ void inverse_root(System s, const double* u, double* scaled)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n * s.n)
        return;
    double x = s.eps[i / s.n];
    if (!(x > 0) || !isfinite(x))
        atomicCAS(&s.state->error, 0, -2);
    scaled[i] = x > 0 ? u[i] / sqrt(x) : 0;
}
} // namespace

void GFN1::Workspace::product(const double* a, const double* b, double* result, cublasOperation_t left,
                              cublasOperation_t right, double alpha, double beta) const
{
    const int n = s.n;
    check_blas(cublasDgemm(blas, left, right, n, n, n, &alpha, a, n, b, n, &beta, result, n));
}

void GFN1::Workspace::orthogonalize(cudaStream_t stream)
{
    if (cholesky)
    {
        const int n = s.n;
        ATV_CUDA_CHECK(cudaMemcpyAsync(u, s.g.overlap, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
        check_solver(cusolverDnDpotrf(cholesky, CUBLAS_FILL_MODE_LOWER, n, u, n, factor_work, factor_size, info));
        identity<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n, x, info, &s.state->error);
        const double one = 1.;
        check_blas(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, n,
                               &one, u, n, x, n));
    }
    else
    {
        eigen.launch(s.n, s.g.overlap, u, s.eps, stream, info, &s.state->error);
        inverse_root<<<grid_size(s.n * s.n), kDefaultBlock, 0, stream>>>(s, u, tmp);
        product(tmp, u, x, CUBLAS_OP_N, CUBLAS_OP_T);
    }
}

void GFN1::Workspace::diagonalize(cudaStream_t stream)
{
    product(h, x, tmp);
    product(x, tmp, orth, CUBLAS_OP_T);
    if (loop.spectrum_step() != gfn1::SpectrumStep::diagonalize)
    {
        predict(stream);
        return;
    }
    eigen.launch(s.n, orth, u, s.eps, stream, info, &s.state->error);
    product(x, u, c);
    // The next Hamiltonian is nearly diagonal in this orbital
    // basis. One Newton step on C^T S C keeps the accumulated
    // basis S-orthonormal to roundoff across Jacobi solves.
    product(s.g.overlap, c, tmp);
    product(c, tmp, orth, CUBLAS_OP_T);
    ATV_CUDA_CHECK(cudaMemcpyAsync(x, c, sizeof(double) * s.n * s.n, cudaMemcpyDeviceToDevice, stream));
    product(c, orth, x, CUBLAS_OP_N, CUBLAS_OP_N, -0.5, 1.5);
    const auto& occupation = populations();
    occupation.fill(s.eps, s.occ, &s.state->entropy, stream);
    occupation.density(blas, c, s.occ, nullptr, tmp, p, stream);
}

void GFN1::retrieve_orbitals_()
{
    const auto& s = work_->s;
    std::vector<double> orbitals(2 * s.n);
    ATV_CUDA_CHECK(cudaMemcpy(orbitals.data(), s.occ, orbitals.size() * sizeof(double), cudaMemcpyDeviceToHost));
    orbitals_ = std::move(orbitals);
    n_alpha_ = work_->n_alpha;
}

std::span<const double> GFN1::last_orbital_energies() const
{
    // Standalone Frame validation may fail before build() runs.
    if (std::isnan(last_energy()))
        return {};
    return std::span<const double>(orbitals_).subspan(orbitals_.size() / 2);
}
double GFN1::last_homo_lumo_gap() const
{
    const auto levels = last_orbital_energies();
    if (n_alpha_ == 0 || n_alpha_ >= levels.size())
        return std::numeric_limits<double>::quiet_NaN();
    return levels[n_alpha_] - levels[n_alpha_ - 1];
}
} // namespace ATV::cuda::semiempirical
