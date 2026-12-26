#include "atomiverse/cuda/dynamics/fix_dfield.cuh"

#include "../observe/internal/polarization.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md {
template class internal::Polarization<ATV::internal::DfieldSample>;
namespace {
struct Displacement : ATV::internal::DisplacementField {
    acc_t* energy;

    __device__ void operator()(ATV::internal::DfieldSample& result,
                               const internal::Moment& mu,
                               double volume) const {
        result = evaluate(mu[0], mu[1], mu[2], volume);
        if (energy)
            atomicAdd(energy, result.energy);
    }
};

__global__ void
apply_field(Frame::Atoms atoms, int n, ForceFault* fault, double dx, double dy,
            const internal::Record<ATV::internal::DfieldSample>* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || result->invalid_volume)
        return;
    const double q = atoms.charge[i];
    add_force_owned(atoms.fx, i, q * dx, fault);
    add_force_owned(atoms.fy, i, q * dy, fault);
    add_force_owned(atoms.fz, i, q * result->sample.ez, fault);
}
} // namespace

void FixDfield::launch(const LaunchContext& ctx) {
    if (polarization_feedback)
        internal::require_positive_volume(ctx.runtime.host_box.volume());
    const Displacement field{
        {ctx.runtime.units, Dx, Dy, Dz, polarization_feedback},
        ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr};
    const auto* result = moments_.reduce(ctx, field);
    if (ctx.forces_requested) {
        const int n = ctx.frame.n_local();
        apply_field<<<grid_size(n), kDefaultBlock, 0,
                      static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame.atoms, n, ctx.frame.force_fault, field.x, field.y,
            result);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ATV::cuda::md
