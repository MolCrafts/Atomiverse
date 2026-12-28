/// @file cuda/scf/hf_control.cu
/// @brief Device acceptance and bounded submission of one HF solve.
#include "atomiverse/cuda/scf/internal/hf_control.cuh"

#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include <stdexcept>
#include <string>

namespace ATV::cuda::scf::internal {
namespace {

__global__ void accept_iteration(HfStatus* status, const int* converged,
                                 const double* energy, int iteration) {
    if (status->iterations || status->failed)
        return;
    if (status->polishing && *converged) {
        status->iterations = iteration;
        status->energy = *energy;
    }
    status->polishing = *converged;
}

/// Runs after every iteration, copies in the accepted one only.
__global__ void keep_accepted(const HfStatus* status, int iteration, int n,
                              const double* C, const double* P,
                              const double* eig, double* snapshot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, nn = n * n;
    if (status->iterations != iteration || i >= nn)
        return;
    snapshot[i] = C[i];
    snapshot[nn + i] = P[i];
    if (i < n)
        snapshot[2 * nn + i] = eig[i];
}

} // namespace

HfControl::HfControl(int n, int spins, cudaStream_t stream)
    : n_(n), stream_(stream), status_(1, HfStatus{}),
      snapshots_(static_cast<std::size_t>(spins) * (2 * n + 1) * n),
      window_(stream) {}

void HfControl::begin() {
    ATV_CUDA_CHECK(cudaMemsetAsync(status(), 0, sizeof(HfStatus), stream_));
}

void HfControl::accept(const SCFWorkspace& ws, const UhfBeta* beta,
                       const double* energy, int step) {
    accept_iteration<<<1, 1, 0, stream_>>>(status(), ws.d_converged, energy,
                                           step + 1);
    const int blocks = cuda::grid_size(n_ * n_, cuda::kDefaultBlock);
    keep_accepted<<<blocks, cuda::kDefaultBlock, 0, stream_>>>(
        status(), step + 1, n_, ws.C, ws.P, ws.eig, snapshot_(0));
    if (beta)
        keep_accepted<<<blocks, cuda::kDefaultBlock, 0, stream_>>>(
            status(), step + 1, n_, beta->C, beta->P, beta->eig, snapshot_(1));
    ATV_CUDA_CHECK(cudaGetLastError());
}

HfStatus HfControl::finish_(const SCFWorkspace& ws, const UhfBeta* beta,
                            double* energy, int cap) {
    const HfStatus result = window_.finish();
    if (!result.iterations)
        throw std::runtime_error(
            result.failed
                ? "CUDA HF: an eigensolver or density guess failed, status "
                      + std::to_string(result.failed)
                : "CUDA HF: SCF did not converge within " + std::to_string(cap)
                      + " iterations. Raise max_iter or add a level shift.");
    const std::size_t nn = static_cast<std::size_t>(n_) * n_;
    const auto restore = [&](int spin, double* C, double* P, double* eig) {
        const double* from = snapshot_(spin);
        ATV_CUDA_CHECK(cudaMemcpyAsync(C, from, nn * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_));
        ATV_CUDA_CHECK(cudaMemcpyAsync(P, from + nn, nn * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_));
        ATV_CUDA_CHECK(cudaMemcpyAsync(eig, from + 2 * nn, n_ * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream_));
    };
    restore(0, ws.C, ws.P, ws.eig);
    if (beta)
        restore(1, beta->C, beta->P, beta->eig);
    ATV_CUDA_CHECK(cudaMemcpyAsync(energy, &status()->energy, sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream_));
    return result;
}

} // namespace ATV::cuda::scf::internal
