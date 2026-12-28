/// @file cuda/scf/delta_scf.cu
/// @brief Device MOM/IMOM selection of a vertically promoted UHF state.
#include "atomiverse/cpu/scf/mean_field_method.h"
#include "atomiverse/cpu/scf/spin_analysis.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/delta_scf.cuh"
#include "cublas_dispatch.cuh"
#include <atomiverse/cuda/device/compat/cub/cub.cuh>

namespace ATV::cuda::scf::internal {
namespace {
constexpr int threads = 128;

void check_blas(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA delta-SCF matrix operation failed");
}

__global__ void score(const double* projection, int k, double* scores,
                      int* indices) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    int j = blockIdx.x;
    double sum = 0;
    for (int i = threadIdx.x; i < k; i += threads) {
        double x = projection[j * k + i];
        sum += x * x;
    }
    double total = Reduce(scratch).Sum(sum);
    if (threadIdx.x == 0) {
        scores[j] = total;
        indices[j] = j;
    }
}

__global__ void gather(int n, const int* order, const double* C,
                       const double* prime, double* occupied,
                       double* selected_prime, double* mask) {
    int j = blockIdx.x, col = order[j];
    if (threadIdx.x == 0)
        mask[col] = 1;
    for (int i = threadIdx.x; i < n; i += threads) {
        occupied[j * n + i] = C[col * n + i];
        selected_prime[j * n + i] = prime[col * n + i];
    }
}

__global__ void seed(int n, int from, int to, const double* C,
                     double* reference) {
    int j = blockIdx.x, col = j == from ? to : j;
    for (int i = threadIdx.x; i < n; i += threads)
        reference[j * n + i] = C[col * n + i];
}

__global__ void keep_mask(const HfStatus* status, int iteration, int n,
                          const double* mask, double* occupations) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (status->iterations == iteration && i < n)
        occupations[i] = mask[i];
}
} // namespace

DeltaScf::Spin::Spin(int n, int count)
    : k(count), weighted(n * k), occupied(n * k), mask(n), occupations(n) {}

DeltaScf::DeltaScf(int n, int na, int nb, cpu::scf::MomStyle style,
                   cudaStream_t stream)
    : n_(n), style_(style), stream_(stream), spins_{{n, na}, {n, nb}},
      projection_(n * std::max(na, nb)), scores_(n), sorted_(n), indices_(n),
      order_(n) {
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
        nullptr, bytes, scores_.data().get(), sorted_.data().get(),
        indices_.data().get(), order_.data().get(), n, 0, 64, stream_));
    scratch_.resize(bytes);
}

void DeltaScf::promote(cublasHandle_t handle, SCFWorkspace& ws, UhfBeta& beta,
                       int from, int to) {
    excited_ = true;
    const double one = 1, zero = 0;
    for (int s = 0; s < 2; ++s) {
        auto& spin = spins_[s];
        double* P = s ? beta.P : ws.P;
        if (!spin.k) {
            ATV_CUDA_CHECK(
                cudaMemsetAsync(P, 0, n_ * n_ * sizeof(double), stream_));
            continue;
        }
        auto* R = spin.occupied.data().get();
        seed<<<spin.k, threads, 0, stream_>>>(n_, s ? -1 : from, to,
                                              s ? beta.C : ws.C, R);
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n_, n_,
                                spin.k, &one, R, n_, R, n_, &zero, P, n_));
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n_, spin.k,
                                n_, &one, ws.S, n_, R, n_, &zero,
                                spin.weighted.data().get(), n_));
    }
}

const double* DeltaScf::select(int s, cublasHandle_t handle, const double* C,
                               double* prime, const double* S) {
    auto& spin = spins_[s];
    int k = spin.k;
    const double one = 1, zero = 0;
    auto* B = spin.weighted.data().get();
    auto* projection = projection_.data().get();
    check_blas(detail::gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, n_, n_, &one,
                            B, n_, C, n_, &zero, projection, k));
    score<<<n_, threads, 0, stream_>>>(projection, k, scores_.data().get(),
                                       indices_.data().get());
    // Stable radix order retains increasing original identity on equal scores.
    size_t bytes = scratch_.size();
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(
        scratch_.data().get(), bytes, scores_.data().get(),
        sorted_.data().get(), indices_.data().get(), order_.data().get(), n_, 0,
        64, stream_));
    auto* mask = spin.mask.data().get();
    auto* occupied = spin.occupied.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(mask, 0, n_ * sizeof(double), stream_));
    // The scores have consumed the projection. Reuse its k*n entries for C′.
    gather<<<k, threads, 0, stream_>>>(n_, order_.data().get(), C, prime,
                                       occupied, projection, mask);
    ATV_CUDA_CHECK(cudaMemcpyAsync(prime, projection, n_ * k * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream_));
    if (style_ == cpu::scf::MomStyle::MOM)
        check_blas(detail::gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n_, k, n_,
                                &one, S, n_, occupied, n_, &zero, B, n_));
    return occupied;
}

void DeltaScf::keep_occupations(const HfStatus* status, int step) {
    for (auto& spin : spins_)
        keep_mask<<<(n_ + threads - 1) / threads, threads, 0, stream_>>>(
            status, step + 1, n_, spin.mask.data().get(),
            spin.occupations.data().get());
    ATV_CUDA_CHECK(cudaGetLastError());
}

std::unique_ptr<cpu::scf::SlaterDeterminant>
DeltaScf::retrieve(const SCFWorkspace& ws, const UhfBeta& beta) {
    using namespace cpu::scf;
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto n = static_cast<size_t>(n_);
    RealMatrix S = RealMatrix::from_shape({n, n}), C[2];
    RealVector eps[2], mask[2];
    ATV_CUDA_CHECK(cudaMemcpy(S.data(), ws.S, S.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    for (int s = 0; s < 2; ++s) {
        auto& spin = spins_[s];
        C[s].resize({n, n});
        eps[s].resize({n});
        mask[s].resize({n});
        ATV_CUDA_CHECK(cudaMemcpy(C[s].data(), s ? beta.C : ws.C,
                                  n_ * n_ * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(eps[s].data(), s ? beta.eig : ws.eig,
                                  n_ * sizeof(double), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(mask[s].data(), spin.occupations.data().get(),
                                  n_ * sizeof(double), cudaMemcpyDeviceToHost));
    }
    auto determinant = std::make_unique<SlaterDeterminant>(
        std::move(C[0]), std::move(eps[0]), std::move(mask[0]), spins_[0].k,
        std::move(C[1]), std::move(eps[1]), std::move(mask[1]), spins_[1].k);
    determinant->set_spin_contamination(compute_spin_contamination(
        cpu::scf::internal::gather_occupied_columns(
            *determinant, SlaterDeterminant::Spin::alpha),
        cpu::scf::internal::gather_occupied_columns(
            *determinant, SlaterDeterminant::Spin::beta),
        S, spins_[0].k, spins_[1].k));
    return determinant;
}
} // namespace ATV::cuda::scf::internal
