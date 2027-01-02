#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/semiempirical/am1.cuh"
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace
{
using ATV::cuda::semiempirical::AM1;

TEST(AM1, ConstructorRejectsUnsupportedSpin)
{
    EXPECT_THROW(AM1(0, 0), std::invalid_argument);
    EXPECT_THROW(AM1(0, 34), std::invalid_argument);
    if constexpr (ATV::cuda::kPrecisionMode == ATV::cuda::PrecisionMode::Double &&
                  std::is_same_v<ATV::StorageReal, double>)
    {
        EXPECT_NO_THROW(AM1(1, 3));
        EXPECT_NO_THROW(AM1(-1, 1));
        EXPECT_NO_THROW(AM1(0, 3));
        EXPECT_NO_THROW(AM1(0, 33));
    }
    else
    {
        EXPECT_THROW(AM1(1, 3), std::invalid_argument);
        EXPECT_THROW(AM1(1, 1), std::invalid_argument);
        EXPECT_THROW(AM1(0, 3), std::invalid_argument);
    }
}

TEST(AM1, BuildChecksChargedElectronCountAndOrbitalLimit)
{
    ATV::cpu::Frame frame(17);
    for (int i = 0; i < 17; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = i == 0 ? 7 : (i <= 4 ? 6 : 1);
        frame.span(ATV::kAtom_x)[i] = 1.4 * i;
        frame.span(ATV::kAtom_y)[i] = frame.span(ATV::kAtom_z)[i] = 0;
    }
    if constexpr (ATV::cuda::kPrecisionMode == ATV::cuda::PrecisionMode::Double &&
                  std::is_same_v<ATV::StorageReal, double>)
    {
        // N(CH3)4 has 32 orbitals and 33 valence electrons before charging.
        AM1 cation(1);
        EXPECT_NO_THROW(cation.build(frame));
        EXPECT_NO_THROW(AM1(-1).build(frame));
        EXPECT_THROW(AM1(1, 2).build(frame), std::invalid_argument);
        for (int q : {33, -33, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
            EXPECT_THROW(AM1(q).build(frame), std::invalid_argument);
        // Same atom count, valid singlet, now 35 orbitals.
        frame.span(ATV::kAtom_atomic_number)[5] = 7;
        EXPECT_THROW(cation.build(frame), std::invalid_argument);
    }
    else
    {
        EXPECT_THROW(AM1(1), std::invalid_argument);
    }
}

#ifndef ATV_GPU_HIP
TEST(AM1, BuildReusesOnlyReleasedIonStorage)
{
    ATV::cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = i;
        frame.span(ATV::kAtom_y)[i] = frame.span(ATV::kAtom_z)[i] = 0;
    }
    if constexpr (ATV::cuda::kPrecisionMode == ATV::cuda::PrecisionMode::Double &&
                  std::is_same_v<ATV::StorageReal, double>)
    {
        AM1(1).build(frame);
        AM1 fresh(1);
        EXPECT_FALSE(fresh.built());
        ATV::cuda::AllocationTally reused;
        {
            const ATV::cuda::AllocationScope scope(reused);
            fresh.build(frame);
        }
        EXPECT_EQ(reused.count, 0u);
        EXPECT_FALSE(fresh.has_density());
        EXPECT_TRUE(fresh.last_charges().empty());
        EXPECT_EQ(fresh.last_scc_iterations(), 0);

        // A simultaneous owner cannot take fresh's buffers.
        AM1 second(1);
        ATV::cuda::AllocationTally simultaneous;
        {
            const ATV::cuda::AllocationScope scope(simultaneous);
            second.build(frame);
        }
        EXPECT_GT(simultaneous.count, 0u);
    }
    else
    {
        EXPECT_THROW(AM1(1), std::invalid_argument);
    }
}
#endif
} // namespace
