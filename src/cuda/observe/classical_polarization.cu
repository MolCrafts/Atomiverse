#include "atomiverse/cuda/observe/classical_polarization.cuh"

#include "internal/polarization.cuh"

namespace ATV::cuda::md {
namespace internal {
template class Polarization<PolarizationSample>;

void FreeDevice::operator()(void* ptr) const noexcept { cudaFree(ptr); }

} // namespace internal

namespace {
struct Observe {
    static constexpr bool require_volume = true;
    __device__ void operator()(internal::PolarizationSample& result,
                               const internal::Moment& mu,
                               double volume) const {
        for (int j = 0; j < 3; ++j) {
            result.mu[j] = mu[j];
            result.p[j] = mu[j] / volume;
        }
    }
};
} // namespace

void ClassicalPolarization::launch(const LaunchContext& ctx) {
    moments_.reduce(ctx, Observe{});
}
} // namespace ATV::cuda::md
