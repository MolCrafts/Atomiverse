/// @file cuda/scf/eigen_solver.cu
/// @brief SCF lifecycle and mapped completion status for the dense solver.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include <stdexcept>
#include <string>

namespace ATV::cuda::scf::internal {
void EigenSolver::build(const SolverContext& ctx, SCFWorkspace& ws) {
    if (d_info_)
        throw std::logic_error("CUDA SCF eigensolver: build called twice");
    if (!ws.H)
        throw std::invalid_argument("CUDA SCF eigensolver: missing H");
    try {
        solver_.build(ws.n, ws.C, ws.eig, static_cast<cudaStream_t>(ctx.stream),
                      true);
        ATV_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_info_),
                                     2 * sizeof(int), cudaHostAllocMapped));
        h_info_[0] = h_info_[1] = 0;
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(
            reinterpret_cast<void**>(&d_info_), h_info_, 0));
    } catch (...) {
        destroy(ctx, ws);
        throw;
    }
}

void EigenSolver::step(const SolverContext& ctx, SCFWorkspace& ws) {
    if (ws.converged)
        return;
    enqueue(ctx, ws);
    ATV_CUDA_CHECK(
        cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    if (h_info_[0] != 0 || h_info_[1] != 0)
        throw std::runtime_error(
            "CUDA SCF eigensolver failed, info=" + std::to_string(h_info_[0])
            + ", input_status=" + std::to_string(h_info_[1]));
}

const int* EigenSolver::enqueue(const SolverContext& ctx, SCFWorkspace& ws) {
    launch(ctx, ws, d_info_);
    return d_info_;
}

void EigenSolver::launch(const SolverContext& ctx, SCFWorkspace& ws,
                         int* status) {
    if (!d_info_)
        throw std::logic_error("CUDA SCF eigensolver: missing workspace");
    solver_.launch(ws.n, ws.H, ws.C, ws.eig,
                   static_cast<cudaStream_t>(ctx.stream), status);
}

void EigenSolver::destroy(const SolverContext&, SCFWorkspace&) {
    solver_.destroy();
    if (h_info_)
        cudaFreeHost(h_info_);
    h_info_ = nullptr;
    d_info_ = nullptr;
}
} // namespace ATV::cuda::scf::internal
