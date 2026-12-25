#include "atomiverse/cuda/observe/classical_polarization.cuh"

#include "atomiverse/cuda/frame/precision.cuh"

namespace ATV::cuda::md {
namespace internal {
__global__ void accumulate_moments(Frame::Atoms a, int n, Box box_arg,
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
    __shared__ MomentReduce::TempStorage storage;
    const Moment sum = MomentReduce(storage).Reduce(m, MomentAdd{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

} // namespace internal

namespace {
struct Observe {
    __device__ void operator()(internal::PolarizationSample& result,
                               const internal::Moment& mu,
                               double volume) const {
        for (int j = 0; j < 3; ++j) {
            result.mu[j] = mu[j];
            result.p[j] = volume > 0 ? mu[j] / volume : 0;
        }
    }
};
} // namespace

void ClassicalPolarization::launch(const LaunchContext& ctx) {
    moments_.reduce(ctx, Observe{});
}
} // namespace ATV::cuda::md
