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

struct FieldForce {
    ForceFault* fault;
    double dx, dy, ez;

    __device__ void operator()(Frame::Atoms a, int i, double q) const {
        add_force_owned(a.fx, i, q * dx, fault);
        add_force_owned(a.fy, i, q * dy, fault);
        add_force_owned(a.fz, i, q * ez, fault);
    }
};

__global__ void
apply_field(Frame::Atoms atoms, int n, ForceFault* fault, double dx, double dy,
            const internal::Record<ATV::internal::DfieldSample>* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || result->invalid_volume || result->triclinic)
        return;
    FieldForce{fault, dx, dy, result->sample.ez}(atoms, i, atoms.charge[i]);
}
} // namespace

void FixDfield::launch(const LaunchContext& ctx) {
    if (polarization_feedback)
        internal::require_positive_volume(ctx.runtime.host_box.volume());
    const Displacement field{
        {ctx.runtime.units, Dx, Dy, Dz, polarization_feedback},
        ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr};
    // Only feedback depends on the completed moment. Vacuum can apply
    // the force while the charge is already in a register.
    if (!polarization_feedback && ctx.forces_requested) {
        moments_.reduce(
            ctx, field,
            FieldForce{ctx.frame.force_fault, field.x, field.y, field.z});
        return;
    }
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
