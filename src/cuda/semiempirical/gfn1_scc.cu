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
__global__ void contract(int shells, const double* q, const double* gamma,
                         const double* gamma3, double* result, int n,
                         const double* p, const double* h0, double* charges) {
    const int i = blockIdx.x;
    const int t = threadIdx.x;
    double value = 0;
    if (i < shells) {
        for (int j = t; j < shells; j += kDefaultBlock)
            value += gamma[i * shells + j] * q[j];
        if constexpr (energy)
            value *= 0.5 * q[i];
        if (!t) {
            const int a = i / 2;
            const double qa = q[2 * a] + q[2 * a + 1];
            const double cubic = gamma3[a] * qa * qa;
            if constexpr (energy) {
                if (i % 2 == 0) {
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
    if (!t)
        result[i] = total;
}

__global__ void add_potential(int n, const int* shell, const double* v,
                              const double* overlap, const double* h0,
                              double* h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        h[i] = h0[i] + 0.5 * (v[shell[i / n]] + v[shell[i % n]]) * overlap[i];
}

__global__ void finish_energy(int n, const double* partial, double width,
                              const double* entropy, double* internal_eh,
                              double* free_eh) {
    double value = 0;
    for (int i = threadIdx.x; i < n; i += kDefaultBlock)
        value += partial[i];
    __shared__ typename Sum::TempStorage buffer;
    const double total = Sum(buffer).Sum(value);
    if (!threadIdx.x) {
        *internal_eh = total;
        *free_eh = total - width * *entropy;
    }
}
} // namespace

Gfn1Scc::Gfn1Scc(int atoms, int orbitals) : n_(orbitals) {
    if (atoms <= 0 || n_ <= 0 || n_ > std::numeric_limits<int>::max() / n_
        || atoms > n_ / 2 || n_ > 4 * atoms || n_ % 2)
        throw std::invalid_argument(
            "GFN1: inconsistent H/C/N/O basis dimensions");
    shells_ = 2 * atoms;
}

void Gfn1Scc::hamiltonian(const double* q, const double* gamma,
                          const double* gamma3, const int* ao_shell,
                          const double* overlap, const double* h0,
                          double* potential, double* h,
                          cudaStream_t stream) const {
    contract<false><<<shells_, kDefaultBlock, 0, stream>>>(
        shells_, q, gamma, gamma3, potential, 0, nullptr, nullptr, nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
    add_potential<<<grid_size(n_ * n_), kDefaultBlock, 0, stream>>>(
        n_, ao_shell, potential, overlap, h0, h);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Scc::electronic_energy(const double* q, const double* gamma,
                                const double* gamma3, const double* density,
                                const double* h0, double width,
                                const double* entropy, double* scratch,
                                double* charges, double* internal_eh,
                                double* free_eh, cudaStream_t stream) const {
    contract<true><<<n_, kDefaultBlock, 0, stream>>>(
        shells_, q, gamma, gamma3, scratch, n_, density, h0, charges);
    ATV_CUDA_CHECK(cudaGetLastError());
    finish_energy<<<1, kDefaultBlock, 0, stream>>>(n_, scratch, width, entropy,
                                                   internal_eh, free_eh);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
