/// @file tests/cuda/dynamics/test_barostat.cu
/// @brief Unit tests of `cuda::md::Barostat` (cuda/dynamics/barostat.cuh): the
///        Berendsen dilation from the kinetic + virial pressure, volume and
///        modulus over every block, and one MD step against the CPU class.
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/dynamics/barostat.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"
#include "cuda/precision_helpers.h"

using namespace ATV;
using atv_test::dynamics::StreamDeviceInput;

TEST(Barostat, LaunchDilatesBoxAndCoordinatesByBerendsenFactor) {
    constexpr int n = 8195; // multiple blocks must use the same dilation
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(10);
    host.meta.get(kStress) = {1000, 2000, 3000, 0, 0, 0};
    host.meta.get(kStressKinetic) = {500, 1000, 1500, 0, 0, 0};
    for (int i = 0; i < n; ++i)
        host.span(kAtom_x)[i] = 1.0;
    StreamDeviceInput input(host);
    ATV::cuda::md::Barostat barostat(1, 10, 1, 2);
    barostat.build({input.context, input.frame});
    barostat.launch(
        {input.context, input.frame, slot_of(md::Phase::end_of_step), 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    ATV::cuda::to_cpu(input.frame, host);
    const double mu = md::berendsen_dilation(3.0, 1.0, 1.0, 10.0, 2.0);
    // Pressure scaling, dilation and storage round at the 10 Å cell scale.
    constexpr double tolerance =
        atv_test::tolerance<ATV::cuda::mixed_t>(1e-12, 4 * 10);
    EXPECT_NEAR(host.box.length(0), 10 * mu, tolerance);
    for (int i = 0; i < n; ++i)
        EXPECT_NEAR(host.span(kAtom_x)[i], mu, tolerance);
    barostat.destroy({input.context, input.frame});
}

TEST(Barostat, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("BerendsenBarostat");
}
