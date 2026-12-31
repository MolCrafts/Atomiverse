/// @file tests/cuda/dynamics/test_brownian.cu
/// @brief Unit tests of `cuda::md::Brownian` (src/cuda/dynamics/brownian.cu):
///        constructor validation, the published name and bindings, and the
///        tagged Philox noise of the overdamped step. The per-coordinate step
///        is tested in test_brownian_step.cpp.
#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/dynamics/brownian.cuh"
#include "cuda/dynamics/noise_helpers.h"

using namespace ATV;

TEST(Brownian, ConstructorRejectsNonPositiveOrNanParameters)
{
    EXPECT_THROW(cuda::md::Brownian(0.0, 0.01, 300.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(-1.0, 0.01, 300.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(1.0, 0.0, 300.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(1.0, 0.01, 0.0), std::invalid_argument);
    EXPECT_THROW(cuda::md::Brownian(std::numeric_limits<double>::quiet_NaN(), 0.01, 300.0), std::invalid_argument);
}

TEST(Brownian, ConstructorStoresTimestepAndDiffusionConstant)
{
    cuda::md::Brownian bd(0.5, 0.02, 300.0, /*seed=*/7);
    EXPECT_DOUBLE_EQ(bd.dt(), 0.5);
    EXPECT_DOUBLE_EQ(bd.D(), 0.02);
}

TEST(Brownian, NameIsBrownianOnTheCudaBackend)
{
    cuda::md::Brownian bd(0.5, 0.02, 300.0, /*seed=*/7);
    EXPECT_EQ(bd.name(), "brownian");
}

TEST(Brownian, DefaultBindingsCoverBothIntegratePhasesAtOrderZero)
{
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

TEST(Brownian, LaunchNoiseFollowsFullWidthTagNotRowOrder)
{
    atv_test::dynamics::expect_noise_independent_of_row_order(
        /*langevin=*/false);
}

TEST(Brownian, LaunchNoiseIsUnitNormalAndIndependentAcrossAxesStepsSeedsAndTags)
{
    atv_test::dynamics::expect_unit_normal_independent_noise(
        /*langevin=*/false);
}
