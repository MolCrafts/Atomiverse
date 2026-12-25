#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/device_verdict.cuh"

namespace ATV::cuda {
namespace {

// A driver typically has one or two policies. A single lane preserves the
// registration-order tie break, including when a later vote is invalid.
__global__ void compose_kernel(DeviceVerdict* state,
                               const DeviceVerdict::Contribution* votes,
                               int count, BigInt iteration) {
    if (state->verdict != Verdict::Continue)
        return;
    int first_required = -1;
    bool satisfied = true;
    for (int i = 0; i < count; ++i) {
        const auto [vote, required] = votes[i];
        if (vote == Verdict::Stop && !state->stop_requested) {
            state->stop_requested = true;
            state->reason_index = i;
        }
        if (required) {
            if (first_required < 0)
                first_required = i;
            satisfied &= vote == Verdict::Converged;
        } else if (vote == Verdict::Converged && !state->error) {
            state->error = DeviceVerdict::undeclared_convergence;
        }
    }
    state->completed = iteration + 1;
    if (state->stop_requested || state->error) {
        state->verdict = Verdict::Stop;
    } else if (first_required >= 0 && satisfied) {
        state->verdict = Verdict::Converged;
        state->reason_index = first_required;
    }
}

} // namespace

void DeviceVerdict::compose(DeviceVerdict* state, const Contribution* votes,
                            int count, BigInt iteration, void* stream) {
    compose_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        state, votes, count, iteration);
    ATV_CUDA_CHECK(cudaGetLastError());
}

} // namespace ATV::cuda
