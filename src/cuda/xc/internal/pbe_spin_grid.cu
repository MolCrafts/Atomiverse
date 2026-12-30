/// @file cuda/xc/internal/pbe_spin_grid.cu
/// @brief Instantiate only the molecular grid with separate multiply and add.
#include "pbe_spin_grid.cuh"

namespace ATV::cuda::xc::internal
{
namespace
{
struct LowDensitySpinPbe
{
    static constexpr double cutoff = electronic::internal::kSpinDensityFloor;
    __device__ electronic::internal::PbeSpinValue operator()(double a, double b, double aa, double ab, double bb) const
    {
        return electronic::internal::pbe_low_density(a, b, aa, ab, bb);
    }
};
} // namespace

void PbeSpinGrid::launch_low_density() const { launch(LowDensitySpinPbe{}); }
} // namespace ATV::cuda::xc::internal
