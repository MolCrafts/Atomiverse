#include "atomiverse/cuda/dynamics/fix_dfield.cuh"

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <bit>

namespace ATV::cuda::md {
namespace {
__global__ void apply_field(Frame::Atoms atoms, int n, ForceFault* fault,
                            double dx, double dy,
                            const internal::PolarizationResult* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const double q = atoms.charge[i];
    add_force_owned(atoms.fx, i, q * dx, fault);
    add_force_owned(atoms.fy, i, q * dy, fault);
    add_force_owned(atoms.fz, i, q * result->ez, fault);
}
} // namespace

std::uint64_t FixDfield::graph_epoch() const {
    const std::array<std::uint64_t, 4> parameters{
        std::bit_cast<std::uint64_t>(Dx), std::bit_cast<std::uint64_t>(Dy),
        std::bit_cast<std::uint64_t>(Dz), polarization_feedback};
    if (parameters != last_parameters_) {
        last_parameters_ = parameters;
        ++epoch_;
    }
    return epoch_;
}

void FixDfield::build(const BuildContext& ctx) {
    field_units_ = ctx.runtime.units.electric_field;
    four_pi_k_ = 4.0 * units::pi * ctx.runtime.units.coulomb_constant();
    moments_.prepare(ctx, polarization_feedback);
}

void FixDfield::launch(const LaunchContext& ctx) {
    const internal::Displacement field{field_units_(Dx), field_units_(Dy),
                                       field_units_(Dz), field_units_.scale(),
                                       four_pi_k_,       polarization_feedback};
    moments_.reduce(ctx, &field);
    if (ctx.forces_requested) {
        const int n = ctx.frame.n_local();
        apply_field<<<grid_size(n), kDefaultBlock, 0,
                      static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            ctx.frame.atoms, n, ctx.frame.force_fault, field.x, field.y,
            moments_.device);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ATV::cuda::md
