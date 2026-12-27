/// @file tests/cuda/dynamics/test_fix_settle.cu
/// @brief Unit tests of `cuda::md::FixSettle` (cuda/dynamics/fix_settle.cuh): one MD step
///        of rigid TIP3P water against the CPU class (alone and under
///        Nose-Hoover), and the constraint fault of an oxygen thrown out of
///        its molecular plane where the CPU twin throws.
#include <cmath>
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

namespace {
void check_coincident_pair(double hh, int moving, double speed) {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(24);
    constexpr double oh = 0.9572;
    const double drift = moving == 0 ? 0.016 : 0;
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i ? 2 : 1;
        f.span(kAtom_mass)[i] = i ? 1.008 : 15.9994;
        f.span(kAtom_x)[i] = 8 + (i == 0 ? 0 : i == 1 ? -hh / 2 : hh / 2);
        f.span(kAtom_y)[i] = i ? 8 - std::sqrt(oh * oh - hh * hh / 4) : 8;
        f.span(kAtom_z)[i] = 9;
        f.span(kAtom_vx)[i] = moving == 0 ? 0.012 : 0;
        f.span(kAtom_vy)[i] = moving == 0 ? 0.014 : 0;
        f.span(kAtom_vz)[i] = i == moving ? drift + speed : drift;
    }
    f.rebuild_tag_index(0, 3);
    cuda::md::MD sim;
    sim.set_units("real");
    sim.set_integrator(cuda::md::VelocityVerlet{1});
    sim.set_neighbor(cuda::NeighborList{8.5, 2});
    sim.set_evaluator(
        cuda::PairLJCut{std::vector<LJTypeCoeff>{{1, 1, 0.1521, 3.1507}}, 8.5});
    cuda::md::FixSettle fix(1, oh, hh);
    fix.add_water(1, 2, 3);
    sim.set_observer(std::move(fix));
    sim.build();
    sim.run(f, 1);
    const int first = (moving + 1) % 3, second = (moving + 2) % 3;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz}) {
        const auto v = f.span(key);
        EXPECT_EQ(v[first], v[second]);
        if (speed == 0)
            EXPECT_EQ(v[moving], v[first]);
    }
    if (speed != 0) {
        const auto vz = f.span(kAtom_vz);
        if (moving == 0) {
            EXPECT_NEAR(vz[0] - vz[1], speed,
                        std::nextafter(drift, 1.) - drift);
        } else {
            EXPECT_NEAR(vz[moving] - vz[0], speed, 1e-9 * speed);
            EXPECT_NEAR(15.9994 * vz[0] + 1.008 * (vz[1] + vz[2]),
                        1.008 * speed, 1e-9 * speed);
        }
    }
}
} // namespace

TEST(FixSettle, LaunchPreservesCommonVelocityUnderTranslation) {
    check_coincident_pair(1.5139006545273224, 0, 0);
}

#ifndef ATV_CUDA_PRECISION_SINGLE
TEST(FixSettle, LaunchPreservesSlowRotationAboutHydrogenAxis) {
    // 1e-11 rad/fs about H–H. The oxygen speed increment is below one
    // float ulp of the drift, so this requires double-precision velocities.
    constexpr double hh = 1.5139;
    check_coincident_pair(hh, 0,
                          1e-11 * std::sqrt(0.9572 * 0.9572 - hh * hh / 4));
}

TEST(FixSettle, LaunchPreservesSlowRotationAboutEitherOHBond) {
    for (int hydrogen : {1, 2}) {
        SCOPED_TRACE(hydrogen);
        check_coincident_pair(1.5139, hydrogen, 1e-11);
    }
}
#endif
