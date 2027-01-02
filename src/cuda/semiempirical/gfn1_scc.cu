/// @file cuda/semiempirical/gfn1_scc.cu
/// @brief GFN1 second- and third-order SCC contractions in Hartree.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh"
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
using Sum = cub::BlockReduce<double, kDefaultBlock>;

// One contiguous gamma row per shell. On the final pass also contract
// one AO column of P and H0 per block, including AOs beyond the shell count.
template <bool energy>
__global__ void contract(Gfn1Shells layout, const double* q, const double* gamma, const double* gamma3, double* result,
                         int n, const double* p, const double* h0, double* charges, double width, const double* entropy,
                         double* free_eh, const double* field_shift)
{
    const int shells = layout.count;
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    double value = 0;
    if (i < shells)
    {
        for (int j = t; j < shells; j += kDefaultBlock)
            value += gamma[i * shells + j] * q[j];
        if constexpr (energy)
            value *= 0.5 * q[i];
        if (!t)
        {
            const int a = layout.atom[i];
            double qa = 0;
            for (int j = layout.first[a]; j < layout.first[a + 1]; ++j)
                qa += q[j];
            const double cubic = gamma3[a] * qa * qa;
            // qa is electron excess, opposite to the published Mulliken charge.
            const double shift = field_shift ? field_shift[a] : 0.;
            if constexpr (energy)
            {
                if (i == layout.first[a])
                {
                    charges[a] = -qa;
                    value += cubic * qa / 3. + shift * qa;
                }
            }
            else
            {
                value += cubic + shift;
            }
        }
    }
    if constexpr (energy)
        for (int j = t; j < n; j += kDefaultBlock)
            value += p[i * n + j] * h0[i * n + j];
    __shared__ typename Sum::TempStorage buffer;
    const double total = Sum(buffer).Sum(value);
    if (!t)
    {
        if constexpr (energy)
        {
            atomicAdd(result, total);
            atomicAdd(free_eh, i ? total : total - width * *entropy);
        }
        else
            result[i] = total;
    }
}

#ifndef ATV_GPU_HIP
__global__ void prepare_inverse(int n, double* factor, double* x, const int* info, int* error)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    bool diagonal = i % (n + 1) == 0;
    x[i] = diagonal ? 1. : 0.;
    // Keep the triangular solve finite after a rejected factorization.
    if (*info || (diagonal && (!(factor[i] > 0.) || !isfinite(factor[i]))))
    {
        factor[i] = x[i];
        if (diagonal)
            atomicCAS(error, 0, -2);
    }
}
#endif

__global__ void add_potential(int n, const int* shell, const double* v, const double* overlap, const double* h0,
                              double* h)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        h[i] = h0[i] + 0.5 * (v[shell[i / n]] + v[shell[i % n]]) * overlap[i];
}

} // namespace

Gfn1Scc::Gfn1Scc(int atoms, int orbitals, Gfn1Shells layout, const double* field_shift)
    : layout_(layout), n_(orbitals), field_shift_(field_shift)
{
    if (atoms <= 0 || n_ <= 0 || n_ > std::numeric_limits<int>::max() / n_ || !layout.first || !layout.atom ||
        layout.count < 2 * atoms || layout.count > 3 * atoms || n_ < layout.count || (n_ - layout.count) % 2 ||
        n_ > 4 * atoms + 5 * (layout.count - 2 * atoms))
        throw std::invalid_argument("GFN1: inconsistent shell or basis dimensions");
}

#ifndef ATV_GPU_HIP
void Gfn1Scc::orthogonalize(cusolverDnHandle_t solver, cublasHandle_t blas, const double* overlap, double* factor,
                            double** batch, double* x, int* info, int* error, cudaStream_t stream) const
{
    ATV_CUDA_CHECK(cudaMemcpyAsync(factor, overlap, sizeof(double) * n_ * n_, cudaMemcpyDeviceToDevice, stream));
    if (cusolverDnDpotrfBatched(solver, CUBLAS_FILL_MODE_LOWER, n_, batch, n_, info, 1) != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("SCC: overlap factorization failed");
    prepare_inverse<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(n_, factor, x, info, error);
    ATV_CUDA_CHECK(cudaGetLastError());
    constexpr double one = 1;
    if (cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n_, n_, &one,
                    factor, n_, x, n_) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("SCC: overlap triangular solve failed");
}
#endif

void Gfn1Scc::hamiltonian(const double* q, const double* gamma, const double* gamma3, const int* ao_shell,
                          const double* overlap, const double* h0, double* potential, double* h,
                          cudaStream_t stream) const
{
    contract<false><<<layout_.count, kDefaultBlock, 0, stream>>>(layout_, q, gamma, gamma3, potential, 0, nullptr,
                                                                 nullptr, nullptr, 0, nullptr, nullptr, field_shift_);
    ATV_CUDA_CHECK(cudaGetLastError());
    add_potential<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(n_, ao_shell, potential, overlap, h0, h);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Scc::electronic_energy(const double* q, const double* gamma, const double* gamma3, const double* density,
                                const double* h0, double width, const double* entropy, double* charges,
                                double* internal_eh, double* free_eh, cudaStream_t stream) const
{
    ATV_CUDA_CHECK(cudaMemsetAsync(internal_eh, 0, sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(free_eh, 0, sizeof(double), stream));
    contract<true><<<n_, kDefaultBlock, 0, stream>>>(layout_, q, gamma, gamma3, internal_eh, n_, density, h0, charges,
                                                     width, entropy, free_eh, field_shift_);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
