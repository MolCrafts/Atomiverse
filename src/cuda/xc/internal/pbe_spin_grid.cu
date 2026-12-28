/// @file cuda/xc/internal/pbe_spin_grid.cu
/// @brief Instantiate only the molecular grid with separate multiply and add.
#include "pbe_spin_grid.cuh"

namespace ATV::cuda::xc::internal {
struct Libxc722SpinPbe {
    static constexpr double cutoff = electronic::internal::kSpinDensityFloor;
    __device__ electronic::internal::PbeSpinValue
    operator()(double a, double b, double aa, double ab, double bb) const {
        return electronic::internal::pbe_libxc722(a, b, aa, ab, bb);
    }
};

void PbeSpinGrid::launch_libxc722() const { launch(Libxc722SpinPbe{}); }
} // namespace ATV::cuda::xc::internal
