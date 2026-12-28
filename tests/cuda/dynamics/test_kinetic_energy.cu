/// @file tests/cuda/dynamics/test_kinetic_energy.cu
/// @brief Unit tests of `cuda::md::KineticEnergy` (cuda/dynamics/kinetic_energy.cuh):
///        the fused block reduction of the kinetic energy and the six
///        kinetic stress components.
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/kinetic_energy.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/dynamics/noise_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;
using atv_test::dynamics::StreamDeviceInput;

TEST(KineticEnergy, LaunchSumsKineticEnergyAndSixStressComponents)
{
    cpu::Frame host(259);
    double expected[7] = {};
    for (int i = 0; i < host.nlocal(); ++i)
    {
        const double m = 1 + i % 3;
        const double x = (i % 5 - 2) * 0.125;
        const double y = (i % 7 - 3) * 0.25;
        const double z = (i % 11 - 5) * 0.5;
        host.span(kAtom_mass)[i] = m;
        host.span(kAtom_vx)[i] = x;
        host.span(kAtom_vy)[i] = y;
        host.span(kAtom_vz)[i] = z;
        const double c = m * units::UnitSystem::lj().kinetic_energy.scale();
        expected[0] += 0.5 * c * (x * x + y * y + z * z);
        expected[1] += c * x * x;
        expected[2] += c * y * y;
        expected[3] += c * z * z;
        expected[4] += c * x * y;
        expected[5] += c * x * z;
        expected[6] += c * y * z;
    }
    StreamDeviceInput input(host);
    ATV::cuda::md::KineticEnergy kinetic;
    kinetic.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    // Bound products of uploaded masses and velocities relative to the tensor
    // magnitude.
    constexpr double relative = atv_test::tolerance<ATV::cuda::mixed_t>(2e-13, 16);
    EXPECT_NEAR(host.meta.get(kKinetic), expected[0], relative * expected[0]);
    const auto stress = host.meta.get(kStressKinetic);
    for (int d = 0; d < 6; ++d)
        EXPECT_NEAR(stress[d], expected[d + 1], relative * std::max(1.0, std::abs(expected[d + 1])));
}
