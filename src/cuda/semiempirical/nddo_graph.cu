/// @file cuda/semiempirical/nddo_graph.cu
/// @brief Capture one physical NDDO iteration for device-controlled replay.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal {
namespace {
__global__ void decide(NddoMetrics* m, NddoMetrics* checks, int cap,
                       double dtol, double etol,
                       cudaGraphConditionalHandle loop) {
    m->decide(cap, dtol, etol);
    if (checks)
        checks[m->iterations - 1] = *m;
    cudaGraphSetConditional(loop, m->verdict == Verdict::Continue);
}

} // namespace

void NddoWorkspace::setup_solver() {
    // Unlike Dsyevd and the large-order DsyevjBatched path, this
    // solver can be captured without reading a norm on the host.
    check_solver(cusolverDnCreateParams(&solver_params));
    std::size_t host_bytes = 0;
    check_solver(cusolverDnXsyevBatched_bufferSize(
        solver, solver_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
        n, CUDA_R_64F, c, n, CUDA_R_64F, eigenvalues, CUDA_R_64F, &eigen_bytes,
        &host_bytes, 1));
    if (host_bytes)
        throw std::runtime_error(
            "CUDA NDDO requires a device-only eigensolver");

    if (eigen_bytes)
        ATV_CUDA_CHECK(device_malloc(&eigen_work, eigen_bytes));
}

void NddoWorkspace::diagonalize(cudaStream_t stream) {
    const auto bytes = sizeof(double) * n * n;
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(c, f, bytes, cudaMemcpyDeviceToDevice, stream));
    check_solver(cusolverDnXsyevBatched(
        solver, solver_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
        n, CUDA_R_64F, c, n, CUDA_R_64F, eigenvalues, CUDA_R_64F, eigen_work,
        eigen_bytes, nullptr, 0, &metrics->eigen_info, 1));
}

void NddoWorkspace::setup_observers(const Plan<cuda::Component>& plan,
                                    int cap) {
    // Each slot already has one physical stage, run by the graph.
    const bool observed =
        std::any_of(plan.slots.begin(), plan.slots.end(),
                    [](const auto& slot) { return slot.ops.size() > 1; });
    if (observed ? check_capacity >= cap : !checks)
        return;
    invalidate_graph();
    if (checks)
        ATV_CUDA_CHECK(cudaFreeHost(checks));
    checks = device_checks = nullptr;
    check_capacity = 0;
    if (observed) {
        ATV_CUDA_CHECK(cudaHostAlloc(&checks, sizeof(NddoMetrics) * cap,
                                     cudaHostAllocMapped));
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(&device_checks, checks, 0));
        check_capacity = cap;
    }
}

void NddoWorkspace::invalidate_graph() noexcept {
    if (graph)
        cudaGraphExecDestroy(graph);
    graph = nullptr;
    if (response_graph)
        cudaGraphExecDestroy(response_graph);
    response_graph = nullptr;
}

void NddoWorkspace::capture(const cuda::Frame& frame, cudaStream_t stream,
                            int cap) {
    if (checks && cap > check_capacity)
        throw std::logic_error(
            "Rebuild NDDO observers after increasing max_iter");
    if (graph && x == frame.atoms.x && y == frame.atoms.y && z == frame.atoms.z
        && captured_cap == cap && captured_density_tol == criterion.density_tol
        && captured_energy_tol == criterion.energy_tol)
        return;
    invalidate_graph();
    auto capture_loop = [&](cudaGraphExec_t& executable, bool response) {
        cudaGraph_t definition = nullptr;
        ATV_CUDA_CHECK(cudaGraphCreate(&definition, 0));
        try {
            cudaGraphConditionalHandle loop;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &loop, definition, 1, cudaGraphCondAssignDefault));
            cudaGraphNodeParams params{};
            params.type = cudaGraphNodeTypeConditional;
            params.conditional.handle = loop;
            params.conditional.type = cudaGraphCondTypeWhile;
            params.conditional.size = 1;
            cudaGraphNode_t node;
            ATV_CUDA_CHECK(cudaGraphAddNode(&node, definition, nullptr, nullptr,
                                            0, &params));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
                stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal));
            cudaGraph_t captured = nullptr;
            try {
                if (response) {
                    rotate(frame, stream, loop);
                } else {
                    diagonalize(stream);
                    density(stream);
                    fock(frame, stream);
                    check(stream);
                    decide<<<1, 1, 0, stream>>>(metrics, device_checks, cap,
                                                criterion.density_tol,
                                                criterion.energy_tol, loop);
                    ATV_CUDA_CHECK(cudaGetLastError());
                }
            } catch (...) {
                cudaStreamEndCapture(stream, &captured);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));

            ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, definition, 0));
        } catch (...) {
            cudaGraphDestroy(definition);
            throw;
        }
        cudaGraphDestroy(definition);
    };
    try {
        capture_loop(graph, false);
        if (occupied < n)
            capture_loop(response_graph, true);
    } catch (...) {
        invalidate_graph();
        throw;
    }
    x = frame.atoms.x;
    y = frame.atoms.y;
    z = frame.atoms.z;
    captured_cap = cap;
    captured_density_tol = criterion.density_tol;
    captured_energy_tol = criterion.energy_tol;
}
} // namespace ATV::cuda::semiempirical::internal
