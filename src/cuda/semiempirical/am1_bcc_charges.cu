/// @file cuda/semiempirical/am1_bcc_charges.cu
/// @brief Device-controlled AM1 populations for standalone graph assignment.
#include "atomiverse/cuda/semiempirical/am1_bcc_charges.h"

#include "../../semiempirical/internal/am1_bcc_assignment.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include <algorithm>
#include <cmath>
#include <utility>

namespace ATV::cuda::semiempirical {
namespace {
using ATV::semiempirical::NDDOResult;
using internal::check_solver;

__global__ void decide(internal::NddoMetrics* m, int cap, double dtol,
                       double etol, cudaGraphConditionalHandle loop) {
    ++m->iterations;
    const bool valid = !m->pair_error && !m->eigen_info && isfinite(m->energy)
                       && isfinite(m->density_delta)
                       && (m->iterations == 1 || isfinite(m->energy_delta));
    const bool converged = m->density_delta <= dtol && m->energy_delta <= etol;
    cudaGraphSetConditional(loop, valid && !converged && m->iterations < cap);
}

// A fresh molecular identity and diagonal guess for each assignment, even
// when two successive graphs happen to have the same atomic numbers.
struct PopulationSolve {
    const cpu::semiempirical::AM1& method;
    // With direct iteration, diagonal population errors can exceed the
    // last density change. Resolve the small net charges after subtraction.
    const double dtol;
    internal::NddoWorkspace w;
    cuda::Frame frame{};
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cusolverDnParams_t solver_params = nullptr;

    explicit PopulationSolve(const cpu::semiempirical::AM1& am1)
        : method(am1), dtol(std::min(am1.density_tol, 1.e-13)),
          w(ATV::semiempirical::SemiEmpiricalMethod::AM1, am1.charge) {}

    ~PopulationSolve() {
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (solver_params)
            cusolverDnDestroyParams(solver_params);
        cuda::destroy(frame);
        if (stream)
            cudaStreamDestroy(stream);
    }

    void build(const cpu::Frame& source) {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        frame = cpu::to_cuda(source);
        w.ensure(frame, stream);
        w.prepare(frame, stream);
        // Unlike Dsyevd and the large-order DsyevjBatched path, this
        // solver can be captured without reading a norm on the host.
        check_solver(cusolverDnCreateParams(&solver_params));
        std::size_t device_bytes = 0, host_bytes = 0;
        check_solver(cusolverDnXsyevBatched_bufferSize(
            w.solver, solver_params, CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER, w.n, CUDA_R_64F, w.c, w.n, CUDA_R_64F,
            w.eigenvalues, CUDA_R_64F, &device_bytes, &host_bytes, 1));
        if (host_bytes)
            throw std::runtime_error(
                "CUDA AM1-BCC requires a device-only eigensolver");
        if (device_bytes > w.eigen_work_size * sizeof(double)) {
            ATV_CUDA_CHECK(cudaFree(w.eigen_work));
            w.eigen_work = nullptr;
            ATV_CUDA_CHECK(device_malloc(&w.eigen_work, device_bytes));
        }

        ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle loop;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &loop, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = loop;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t node;
        ATV_CUDA_CHECK(
            cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
            cudaStreamCaptureModeThreadLocal));
        cudaGraph_t captured = nullptr;
        try {
            const auto bytes = sizeof(double) * w.n * w.n;
            ATV_CUDA_CHECK(cudaMemcpyAsync(w.c, w.f, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
            check_solver(cusolverDnXsyevBatched(
                w.solver, solver_params, CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_LOWER, w.n, CUDA_R_64F, w.c, w.n, CUDA_R_64F,
                w.eigenvalues, CUDA_R_64F, w.eigen_work, device_bytes, nullptr,
                0, &w.metrics->eigen_info, 1));
            w.density(stream);
            w.fock(frame, stream);
            w.check(stream);
            // density() swaps pointers during capture only. Feed its output
            // back to the fixed input address recorded by the residual node.
            ATV_CUDA_CHECK(cudaMemcpyAsync(w.next, w.p, bytes,
                                           cudaMemcpyDeviceToDevice, stream));
            decide<<<1, 1, 0, stream>>>(w.metrics, method.max_iter, dtol,
                                        method.energy_tol, loop);
            ATV_CUDA_CHECK(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &captured);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }

    const NDDOResult& run(const cpu::Frame&) {
        ATV_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        internal::atomic_charges(w.n_atoms, w.n, w.atoms, w.p, w.charges,
                                 stream);
        ATV_CUDA_CHECK(cudaMemcpyAsync(w.host_metrics, w.metrics,
                                       sizeof(*w.metrics),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto& m = *w.host_metrics;
        if (m.pair_error || m.eigen_info || !std::isfinite(m.energy)
            || !(m.density_delta <= dtol
                 && m.energy_delta <= method.energy_tol))
            throw std::runtime_error(
                "CUDA AM1-BCC SCF failed or did not converge");
        w.record_energy(m.energy);
        w.result.iterations = m.iterations;
        w.result.converged = true;
        w.download(stream);
        return w.result;
    }
};
} // namespace

AM1BCCCharges::AM1BCCCharges(const cpu::semiempirical::AM1& method,
                             std::string_view correction)
    : method_(method), correction_(correction) {
    ATV::semiempirical::internal::validate_am1_bcc(method.multiplicity,
                                                   correction_);
    if (method.max_iter <= 0 || !std::isfinite(method.density_tol)
        || method.density_tol <= 0 || !std::isfinite(method.energy_tol)
        || method.energy_tol <= 0)
        throw std::invalid_argument(
            "CUDA AM1-BCC requires positive finite SCF controls");
}

std::vector<double> AM1BCCCharges::assign(molrs::FrameRef& molecule) {
    PopulationSolve solve(method_);
    auto charges = ATV::semiempirical::internal::assign_am1_bcc(
        solve, correction_, molecule);
    last_result_ = std::move(solve.w.result);
    return charges;
}
} // namespace ATV::cuda::semiempirical
