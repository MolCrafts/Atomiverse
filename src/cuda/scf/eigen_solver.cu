/// @file cuda/scf/eigen_solver.cu
/// @brief SCF lifecycle and device status of the dense solver.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/eigen_solver.cuh"
#include <stdexcept>

namespace ATV::cuda::scf::internal {
void EigenSolver::build(const SolverContext& ctx, SCFWorkspace& ws) {
    if (d_info_)
        throw std::logic_error("CUDA SCF eigensolver: build called twice");
    if (!ws.H)
        throw std::invalid_argument("CUDA SCF eigensolver: missing H");
    try {
        solver_.build(ws.n, ws.C, ws.eig,
                      static_cast<cudaStream_t>(ctx.stream));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&d_info_, 2 * sizeof(int)));
    } catch (...) {
        destroy();
        throw;
    }
}

const int* EigenSolver::enqueue(const SolverContext& ctx, SCFWorkspace& ws,
                                int* first_error) {
    launch(ctx, ws, d_info_, first_error);
    return d_info_;
}

void EigenSolver::launch(const SolverContext& ctx, SCFWorkspace& ws,
                         int* status, int* first_error) {
    if (!d_info_)
        throw std::logic_error("CUDA SCF eigensolver: missing workspace");
    solver_.launch(ws.n, ws.H, ws.C, ws.eig,
                   static_cast<cudaStream_t>(ctx.stream), status, first_error);
}

void EigenSolver::destroy() {
    solver_.destroy();
    cudaFree(d_info_);
    d_info_ = nullptr;
}
} // namespace ATV::cuda::scf::internal
