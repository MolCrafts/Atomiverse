#include "atomiverse/cuda/dynamics/fix_dfield.cuh"

#include "../observe/internal/polarization.cuh"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md {
template class internal::Polarization<internal::DfieldSample>;
namespace {
struct Displacement {
    double x, y, z, scale, four_pi_k;
    bool require_volume;
    acc_t* energy;

    __device__ void operator()(internal::DfieldSample& result,
                               const internal::Moment& mu,
                               double volume) const {
        result.pz = volume > 0 ? mu[2] / volume : 0;
        const double ez = require_volume ? z - four_pi_k * result.pz : z;
        result.ez = ez;
        result.reported_ez = ez / scale;
        const double axial =
            require_volume ? volume * ez * ez / (2 * four_pi_k) : -z * mu[2];
        result.energy = axial - x * mu[0] - y * mu[1];
        if (energy)
            atomicAdd(energy, result.energy);
    }
};

__global__ void
apply_field(Frame::Atoms atoms, int n, ForceFault* fault, double dx, double dy,
            const internal::Record<internal::DfieldSample>* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || result->invalid_volume)
        return;
    const double q = atoms.charge[i];
    add_force_owned(atoms.fx, i, q * dx, fault);
    add_force_owned(atoms.fy, i, q * dy, fault);
    add_force_owned(atoms.fz, i, q * result->sample.ez, fault);
}
} // namespace

std::uint64_t FixDfield::graph_epoch() const {
    return revision_.observe(Dx, Dy, Dz, polarization_feedback);
}

void FixDfield::build(const BuildContext& ctx) {
    field_units_ = ctx.runtime.units.electric_field;
    four_pi_k_ = 4.0 * units::pi * ctx.runtime.units.coulomb_constant();
    moments_.prepare(ctx, polarization_feedback);
}

void FixDfield::launch(const LaunchContext& ctx) {
    if (polarization_feedback)
        internal::require_positive_volume(ctx.runtime.host_box.volume());
    const Displacement field{field_units_(Dx),
                             field_units_(Dy),
                             field_units_(Dz),
                             field_units_.scale(),
                             four_pi_k_,
                             polarization_feedback,
                             ctx.energy_requested ? &ctx.frame.scalars->energy
                                                  : nullptr};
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
