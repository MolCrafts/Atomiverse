#include "replay_trace.cuh"

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/frame.cuh"

namespace {
__global__ void record(ReplayTrace::State* out, ATV::cuda::Frame::Atoms atoms,
                       const ATV::SystemScalars* scalars) {
    *out = {atoms.x[1], scalars->energy, scalars->energy_pair, atoms.image[3]};
}
} // namespace

void ReplayTrace::build(const ATV::cuda::BuildContext&) {
    if (!states.empty())
        ATV_CUDA_CHECK(
            ATV::cuda::device_malloc(&device, states.size() * sizeof(State)));
}

void ReplayTrace::launch(const ATV::cuda::LaunchContext& ctx) {
    record<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        device + (ctx.step - offset), ctx.frame.atoms, ctx.frame.scalars);
}

void ReplayTrace::on_retrieve(const ATV::cuda::BuildContext&) {
    if (!states.empty())
        ATV_CUDA_CHECK(cudaMemcpy(states.data(), device,
                                  states.size() * sizeof(State),
                                  cudaMemcpyDeviceToHost));
}

void ReplayTrace::destroy(const ATV::cuda::DestroyContext&) {
    if (device)
        ATV_CUDA_CHECK(cudaFree(device));
    device = nullptr;
}
