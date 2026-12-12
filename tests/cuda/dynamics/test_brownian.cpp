/// @file tests/cuda/dynamics/test_brownian.cpp
/// @brief Host unit tests of `cuda::md::Brownian` (cuda/dynamics/brownian.cuh):
///        constructor validation, the published name and bindings, and the
///        `launch()` of a build without the device kernel
///        (src/cuda/dynamics/brownian.cpp).
///
/// The per-coordinate step functions the kernel calls are tested in
/// test_brownian_step.cpp.
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/dynamics/brownian.cuh"
#include "atomiverse/cuda/frame/frame.cuh"

using namespace ATV;

TEST(Brownian, ConstructorRejectsNonPositiveOrNanParameters) {
    EXPECT_THROW(cuda::md::Brownian(0.0, 0.01, 300.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(-1.0, 0.01, 300.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(1.0, 0.0, 300.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(1.0, 0.01, 0.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(std::numeric_limits<double>::quiet_NaN(),
                                    0.01, 300.0),
                 std::invalid_argument);
}

TEST(Brownian, ConstructorStoresTimestepAndDiffusionConstant) {
    cuda::md::Brownian bd(0.5, 0.02, 300.0, /*seed=*/7);
    EXPECT_DOUBLE_EQ(bd.dt(), 0.5);
    EXPECT_DOUBLE_EQ(bd.D(), 0.02);
}

TEST(Brownian, NameIsBrownianOnTheCudaBackend) {
    cuda::md::Brownian bd(0.5, 0.02, 300.0, /*seed=*/7);
    EXPECT_EQ(bd.name(), "brownian");
}

TEST(Brownian, DefaultBindingsCoverBothIntegratePhasesAtOrderZero) {
    cuda::md::Brownian bd(0.5, 0.02, 300.0, /*seed=*/7);
    const auto bindings = bd.default_bindings();
    ASSERT_EQ(bindings.size(), 2u);
    EXPECT_EQ(bindings[0].kind, PhaseKind::MD);
    EXPECT_EQ(bindings[1].kind, PhaseKind::MD);
    EXPECT_EQ(bindings[0].phase, slot_of(md::Phase::initial_integrate));
    EXPECT_EQ(bindings[1].phase, slot_of(md::Phase::final_integrate));
    EXPECT_EQ(bindings[0].order, 0);
    EXPECT_EQ(bindings[1].order, 0);
}

#ifndef ATV_HAS_CUDA
TEST(Brownian, LaunchNamesMissingKernelInHostBuild) {
    cuda::md::Brownian bd(1.0, 0.01, 300.0, 1);
    cuda::Context runtime;
    cuda::Frame frame;
    const cuda::LaunchContext final_phase{
        runtime, frame, slot_of(md::Phase::final_integrate), 0};
    EXPECT_NO_THROW(bd.launch(final_phase));

    const cuda::LaunchContext move{runtime, frame,
                                   slot_of(md::Phase::initial_integrate), 0};
    try {
        bd.launch(move);
        FAIL() << "missing kernel must throw";
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("brownian_integrate"), std::string::npos)
            << message;
    }
}
#endif
