#include "atomiverse/core/force_tolerances.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/criterion.cuh"

namespace ATV::cuda {
namespace {
__global__ void force_judge(const ConvergenceMetrics* m, int* slot, double ftol,
                            double rms_ftol, double max_dtol, double rms_dtol,
                            double etol) {
    *slot = static_cast<int>(
        meets_force_tolerances(*m, ftol, rms_ftol, max_dtol, rms_dtol, etol)
            ? Verdict::Converged
            : Verdict::Continue);
}
__global__ void nan_judge(const ConvergenceMetrics* m, int* slot) {
    *slot = static_cast<int>(isfinite(m->energy) ? Verdict::Continue
                                                 : Verdict::Stop);
}
} // namespace
void ForceConverged::judge(const JudgeContext& ctx) {
    force_judge<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        ctx.metrics, ctx.verdict, ftol_, rms_ftol_, max_dtol_, rms_dtol_,
        etol_);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void StopOnNaN::judge(const JudgeContext& ctx) {
    nan_judge<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        ctx.metrics, ctx.verdict);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda
