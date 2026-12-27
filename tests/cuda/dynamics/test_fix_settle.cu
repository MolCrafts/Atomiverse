/// @file tests/cuda/dynamics/test_fix_settle.cu
/// @brief Unit tests of `cuda::md::FixSettle` (cuda/dynamics/fix_settle.cuh): one MD step
///        of rigid TIP3P water against the CPU class (alone and under
///        Nose-Hoover), and the constraint fault of an oxygen thrown out of
///        its molecular plane where the CPU twin throws.
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/dynamics/fix_settle.h"
#include "atomiverse/cuda/dynamics/fix_settle.cuh"
#include "cuda/dynamics/md_parity_helpers.h"

using namespace ATV;
namespace parity = atv_test::dynamics;

TEST(FixSettle, ConstructorRejectsInfiniteImpulseTimestep) {
    EXPECT_THROW(cuda::md::FixSettle{std::numeric_limits<double>::infinity()},
                 std::invalid_argument);
}

TEST(FixSettle, LaunchMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("SettleWater");
}

TEST(FixSettle, LaunchUnderNoseHooverMatchesCpuAfterOneMdStep) {
    atv_test::dynamics::expect_one_step_matches_cpu("SettleWaterNoseHoover");
}

TEST(FixSettle, LaunchRaisesConstraintFaultWhereCpuThrowsOnOutOfPlaneOxygen) {
    // One oxygen leaves its molecular plane by far more than the
    // molecule's own size in one step (1.6 Å against the 0.066 Å oxygen
    // offset from the centre of mass): the CPU twin throws, the device
    // raises the constraint fault and the run's retrieve throws.
    auto broken = [] {
        cpu::Frame f = parity::water();
        f.span(kAtom_vz)[0] = 8.0;
        return f;
    };
    const parity::Case& c = parity::case_named("SettleWater");
    {
        cpu::Frame f = broken();
        EXPECT_THROW(parity::run_on<cpu::md::MD>(
                         f, c.system, parity::mount_cpu_forces, c.cpu, 2),
                     std::runtime_error);
    }
    cpu::Frame f = broken();
    try {
        parity::run_on<cuda::md::MD>(f, c.system, parity::mount_cuda_forces,
                                     c.gpu, 2);
        ADD_FAILURE() << "the CUDA run did not fault";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("constraint"), std::string::npos)
            << e.what();
    }
}
