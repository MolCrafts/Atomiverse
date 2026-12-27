/// @file cuda/semiempirical/gfn1_scc.cu
/// @brief GFN1 second- and third-order SCC contractions in Hartree.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_scc.cuh"
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal {
namespace {
using Sum = cub::BlockReduce<double, kDefaultBlock>;

// One contiguous gamma row per shell. On the final pass also contract
// one AO column of P and H0 per block, including AOs beyond the shell count.
template <bool energy>
__global__ void contract(IpeaShells map, int shells, const double* q,
                         const double* gamma, const double* gamma3,
                         double* result, int n, const double* p,
                         const double* h0, double* charges) {
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    double value = 0;
    if (i < shells) {
        for (int j = t; j < shells; j += kDefaultBlock)
            value += gamma[i * shells + j] * q[j];
        if constexpr (energy)
            value *= 0.5 * q[i];
        if (!t) {
            const int a = map.atom(i);
            const int first = map.first(a);
            double qa = q[first] + q[first + 1];
            if (map.first(a + 1) - first == 3)
                qa += q[first + 2];
            const double cubic = gamma3[a] * qa * qa;
            if constexpr (energy) {
                if (i == first) {
                    charges[a] = -qa;
                    value += cubic * qa / 3.;
                }
            } else {
                value += cubic;
            }
        }
    }
    if constexpr (energy)
        for (int j = t; j < n; j += kDefaultBlock)
            value += p[i * n + j] * h0[i * n + j];
    __shared__ typename Sum::TempStorage buffer;
    const double total = Sum(buffer).Sum(value);
    if (!t) {
        if constexpr (energy)
            atomicAdd(result, total);
        else
            result[i] = total;
    }
}

#ifndef ATV_GPU_HIP
__global__ void prepare_inverse(int n, double* factor, double* x,
                                const int* info, int* error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    bool diagonal = i % (n + 1) == 0;
    x[i] = diagonal ? 1. : 0.;
    // Keep the triangular solve finite after a rejected factorization.
    if (*info || (diagonal && (!(factor[i] > 0.) || !isfinite(factor[i])))) {
        factor[i] = x[i];
        if (diagonal)
            atomicCAS(error, 0, -2);
    }
}
#endif

__global__ void add_potential(int n, const int* shell, const double* v,
                              const double* overlap, const double* h0,
                              double* h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        h[i] = h0[i] + 0.5 * (v[shell[i / n]] + v[shell[i % n]]) * overlap[i];
}

__global__ void finish_energy(double width, const double* entropy,
                              const double* internal_eh, double* free_eh) {
    *free_eh = *internal_eh - width * *entropy;
}
} // namespace

Gfn1Scc::Gfn1Scc(int atoms, int orbitals, IpeaShells ipea)
    : ipea_(ipea), n_(orbitals) {
    if (atoms <= 0 || n_ <= 0 || n_ > std::numeric_limits<int>::max() / n_
        || atoms > n_ / 2
        || (ipea.count ? (!ipea.centers || !ipea.offsets
                          || ipea.count < 2 * atoms || ipea.count > 3 * atoms
                          || n_ != 2 * atoms + 3 * (ipea.count - 2 * atoms))
                       : (n_ > 4 * atoms || n_ % 2)))
        throw std::invalid_argument(
            "GFN1: inconsistent H/C/N/O basis dimensions");
    shells_ = ipea.count ? ipea.count : 2 * atoms;
}

#ifndef ATV_GPU_HIP
void Gfn1Scc::orthogonalize(cusolverDnHandle_t solver, cublasHandle_t blas,
                            const double* overlap, double* factor,
                            double** batch, double* x, int* info, int* error,
                            cudaStream_t stream) const {
    ATV_CUDA_CHECK(cudaMemcpyAsync(factor, overlap, sizeof(double) * n_ * n_,
                                   cudaMemcpyDeviceToDevice, stream));
    if (cusolverDnDpotrfBatched(solver, CUBLAS_FILL_MODE_LOWER, n_, batch, n_,
                                info, 1)
        != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error("SCC: overlap factorization failed");
    prepare_inverse<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(
        n_, factor, x, info, error);
    ATV_CUDA_CHECK(cudaGetLastError());
    constexpr double one = 1;
    if (cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                    CUBLAS_DIAG_NON_UNIT, n_, n_, &one, factor, n_, x, n_)
        != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("SCC: overlap triangular solve failed");
}
#endif

void Gfn1Scc::hamiltonian(const double* q, const double* gamma,
                          const double* gamma3, const int* ao_shell,
                          const double* overlap, const double* h0,
                          double* potential, double* h,
                          cudaStream_t stream) const {
    contract<false><<<shells_, kDefaultBlock, 0, stream>>>(
        ipea_, shells_, q, gamma, gamma3, potential, 0, nullptr, nullptr,
        nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
    add_potential<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(
        n_, ao_shell, potential, overlap, h0, h);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Scc::electronic_energy(const double* q, const double* gamma,
                                const double* gamma3, const double* density,
                                const double* h0, double width,
                                const double* entropy, double* charges,
                                double* internal_eh, double* free_eh,
                                cudaStream_t stream) const {
    ATV_CUDA_CHECK(cudaMemsetAsync(internal_eh, 0, sizeof(double), stream));
    contract<true><<<n_, kDefaultBlock, 0, stream>>>(ipea_, shells_, q, gamma,
                                                     gamma3, internal_eh, n_,
                                                     density, h0, charges);
    ATV_CUDA_CHECK(cudaGetLastError());
    finish_energy<<<1, 1, 0, stream>>>(width, entropy, internal_eh, free_eh);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
