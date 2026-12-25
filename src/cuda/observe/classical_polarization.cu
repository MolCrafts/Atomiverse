#include "atomiverse/cuda/observe/classical_polarization.cuh"

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md::internal {
namespace {
using Reduce = cub::BlockReduce<Moment, kDefaultBlock>;
using Add = SumComponents<double, 3>;

__global__ void accumulate(Frame::Atoms a, int n, Box box_arg,
                           Moment* partials) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    Moment m{};
    if (i < n) {
        const double q = a.charge[i];
        const auto box = box_arg.current();
        const auto* image = a.image + 3 * i;
        m[0] = q
               * (load_position(a.x, a.x_corr, i)
                  + double(image[0]) * box.length(0));
        m[1] = q
               * (load_position(a.y, a.y_corr, i)
                  + double(image[1]) * box.length(1));
        m[2] = q
               * (load_position(a.z, a.z_corr, i)
                  + double(image[2]) * box.length(2));
    }
    __shared__ Reduce::TempStorage storage;
    const Moment sum = Reduce(storage).Reduce(m, Add{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

template <bool Apply>
__global__ void finalize(const Moment* partials, int count, Box box_arg,
                         PolarizationResult* result, Displacement d,
                         acc_t* energy) {
    Moment m{};
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        m = Add{}(m, partials[i]);
    __shared__ Reduce::TempStorage storage;
    const Moment mu = Reduce(storage).Reduce(m, Add{});
    if (threadIdx.x != 0)
        return;
    const double volume = box_arg.current().volume();
    for (int j = 0; j < 3; ++j) {
        result->mu[j] = mu[j];
        result->p[j] = volume > 0 ? mu[j] / volume : 0;
    }
    if constexpr (Apply) {
        const double ez = d.feedback ? d.z - d.four_pi_k * result->p[2] : d.z;
        result->ez = ez;
        result->reported_ez = ez / d.scale;
        const double axial =
            d.feedback ? volume * ez * ez / (2 * d.four_pi_k) : -d.z * mu[2];
        result->energy = axial - d.x * mu[0] - d.y * mu[1];
        if (energy)
            atomicAdd(energy, result->energy);
    }
}

void require_positive_volume(const Box& box) {
    if (!(box.volume() > 0))
        throw std::runtime_error(
            "Itinerant polarization requires positive cell volume");
}
} // namespace

void Polarization::prepare(const BuildContext& ctx, bool require_volume) {
    const auto& box = ctx.runtime.host_box;
    if (!box.ortho)
        throw std::runtime_error(
            "Itinerant polarization requires an orthorhombic cell");
    if (require_volume)
        require_positive_volume(box);
    const int count = grid_size(ctx.frame.capacity());
    if (count > blocks_) {
        Moment* next = nullptr;
        ATV_CUDA_CHECK(device_malloc(&next, count * sizeof(Moment)));
        ATV_CUDA_CHECK(cudaFree(partials_));
        partials_ = next;
        blocks_ = count;
    }
    if (!device) {
        ATV_CUDA_CHECK(device_malloc(&device, sizeof(*device)));
        ATV_CUDA_CHECK(cudaMemset(device, 0, sizeof(*device)));
    }
}

void Polarization::reduce(const LaunchContext& ctx, const Displacement* field) {
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int n = ctx.frame.n_local();
    const int count = grid_size(n);
    const auto box = ctx.runtime.host_box;
    if (field && field->feedback)
        require_positive_volume(box);
    accumulate<<<count, kDefaultBlock, 0, stream>>>(ctx.frame.atoms, n, box,
                                                    partials_);
    if (field)
        finalize<true><<<1, kDefaultBlock, 0, stream>>>(
            partials_, count, box, device, *field,
            ctx.energy_requested ? &ctx.frame.scalars->energy : nullptr);
    else
        finalize<false><<<1, kDefaultBlock, 0, stream>>>(
            partials_, count, box, device, Displacement{}, nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Polarization::retrieve() {
    ATV_CUDA_CHECK(
        cudaMemcpy(&host, device, sizeof(host), cudaMemcpyDeviceToHost));
}

void Polarization::release() {
    ATV_CUDA_CHECK(cudaFree(partials_));
    ATV_CUDA_CHECK(cudaFree(device));
    partials_ = nullptr;
    device = nullptr;
    blocks_ = 0;
}
} // namespace ATV::cuda::md::internal
