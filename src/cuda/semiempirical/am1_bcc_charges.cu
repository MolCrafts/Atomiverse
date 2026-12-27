/// @file cuda/semiempirical/am1_bcc_charges.cu
/// @brief Device-controlled AM1 populations for standalone graph assignment.
#include "atomiverse/cuda/semiempirical/am1_bcc_charges.h"

#include "../../semiempirical/internal/am1_bcc_assignment.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "nddo_loop.cuh"
#include <cmath>

namespace ATV::cuda::semiempirical {
namespace {
using ATV::semiempirical::NDDOResult;
// A fresh molecular identity and diagonal guess for each assignment, even
// when two successive graphs happen to have the same atomic numbers.
struct PopulationSolve {
    const cpu::semiempirical::AM1& method;
    internal::NddoWorkspace w;
    cuda::Frame frame{};
    cudaStream_t stream = nullptr;
    explicit PopulationSolve(const cpu::semiempirical::AM1& am1)
        : method(am1),
          w(ATV::semiempirical::SemiEmpiricalMethod::AM1, am1.charge) {}

    ~PopulationSolve() {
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
        w.criterion.density_tol = method.density_tol;
        w.criterion.energy_tol = method.energy_tol;
    }

    NDDOResult& run(const cpu::Frame& source) {
        build(source);
        internal::launch_scf(w, stream, method.max_iter, [&] {
            w.diagonalize(stream);
            w.density(stream);
            w.fock(frame, stream);
            w.check(stream);
        });
        internal::atomic_charges(w.n_atoms, w.n, w.atoms, w.p, w.charges,
                                 stream);
        ATV_CUDA_CHECK(cudaMemcpyAsync(w.host_metrics, w.metrics,
                                       sizeof(*w.metrics),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto& m = *w.host_metrics;
        if (m.failed || m.pair_error || m.eigen_info || !std::isfinite(m.energy)
            || !(m.density_delta <= method.density_tol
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
    ATV::semiempirical::internal::configure_am1_bcc(method_, correction_);
    if (method.max_iter <= 0 || !std::isfinite(method.density_tol)
        || method.density_tol <= 0 || !std::isfinite(method.energy_tol)
        || method.energy_tol <= 0)
        throw std::invalid_argument(
            "CUDA AM1-BCC requires positive finite SCF controls");
}

std::vector<double> AM1BCCCharges::assign(molrs::FrameRef& molecule) {
    PopulationSolve solve(method_);
    using ATV::semiempirical::internal::assign_am1_bcc;
    return assign_am1_bcc(solve, correction_, molecule, last_result_);
}
} // namespace ATV::cuda::semiempirical
