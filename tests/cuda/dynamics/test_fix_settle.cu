/// @file tests/cuda/dynamics/test_fix_settle.cu
/// @brief Unit tests of `cuda::md::FixSettle` (cuda/dynamics/fix_settle.cuh): one MD step
///        of rigid TIP3P water against the CPU class (alone and under
///        Nose-Hoover), and the constraint fault of an oxygen thrown out of
///        its molecular plane where the CPU twin throws. Also the velocity
///        solve alone on slow pairs and on corrupted velocities.
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/dynamics/fix_settle.h"
#include "atomiverse/cuda/dynamics/fix_settle.cuh"
#include "cuda/dynamics/md_parity_helpers.h"
#include "cuda/dynamics/noise_helpers.h"

using namespace ATV;
namespace parity = atv_test::dynamics;

TEST(FixSettle, ConstructorRejectsInfiniteImpulseTimestep)
{
    EXPECT_THROW(cuda::md::FixSettle{std::numeric_limits<double>::infinity()}, std::invalid_argument);
}

TEST(FixSettle, LaunchMatchesCpuAfterOneMdStep) { atv_test::dynamics::expect_one_step_matches_cpu("SettleWater"); }

TEST(FixSettle, LaunchUnderNoseHooverMatchesCpuAfterOneMdStep)
{
    atv_test::dynamics::expect_one_step_matches_cpu("SettleWaterNoseHoover");
}

TEST(FixSettle, LaunchRaisesConstraintFaultWhereCpuThrowsOnOutOfPlaneOxygen)
{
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
        EXPECT_THROW(parity::run_on<cpu::md::MD>(f, c.system, parity::mount_cpu_forces, c.cpu, 2), std::runtime_error);
    }
    cpu::Frame f = broken();
    try
    {
        parity::run_on<cuda::md::MD>(f, c.system, parity::mount_cuda_forces, c.gpu, 2);
        ADD_FAILURE() << "the CUDA run did not fault";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("constraint"), std::string::npos) << e.what();
    }
}

namespace
{
constexpr double kOH = 0.9572;
constexpr double kHH = 1.5139;

/// Rigid waters in many orientations that turn about one of their bonds, so
/// the relative velocity of that pair is only `speed` [A/ps], plus velocities
/// of up to 20 A/ps along the bonds, as one step of the forces gives, which
/// the projection has to remove.
cpu::Frame slow_pairs(int waters, double speed)
{
    cpu::Frame f(3 * waters);
    f.box = cpu::Box::cubic(24);
    std::mt19937 engine(7);
    std::uniform_real_distribution<double> uniform(-1, 1);
    for (int w = 0; w < waters; ++w)
    {
        auto vector = [&] {
            std::array<double, 3> v{};
            for (auto& x : v)
                x = uniform(engine);
            return v;
        };
        auto cross = [](const auto& a, const auto& b) {
            return std::array<double, 3>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                         a[0] * b[1] - a[1] * b[0]};
        };
        auto unit = [](auto v) {
            const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for (auto& x : v)
                x /= n;
            return v;
        };
        const auto ex = unit(vector());
        const auto ez = unit(cross(ex, vector()));
        const auto ey = cross(ez, ex);
        const auto origin = vector();
        const auto drift = vector();
        const double height = std::sqrt(kOH * kOH - kHH * kHH / 4);
        std::array<double, 3> r[3]{};
        for (int d = 0; d < 3; ++d)
        {
            r[1][d] = -kHH / 2 * ex[d] + height * ey[d];
            r[2][d] = kHH / 2 * ex[d] + height * ey[d];
        }
        constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        std::array<double, 3> bond[3];
        for (int c = 0; c < 3; ++c)
        {
            for (int d = 0; d < 3; ++d)
                bond[c][d] = r[pairs[c][1]][d] - r[pairs[c][0]][d];
            bond[c] = unit(bond[c]);
        }
        const auto& axis = bond[w % 3];
        const auto across = unit(cross(axis, ez));
        std::array<double, 3> turn{};
        for (int d = 0; d < 3; ++d)
            turn[d] = 5 * axis[d] + speed / (w % 3 == 2 ? kHH : kOH) * across[d];
        constexpr double mass[] = {15.9994, 1.008, 1.008};
        std::array<double, 3> v[3];
        for (int a = 0; a < 3; ++a)
        {
            v[a] = cross(turn, r[a]);
            for (int d = 0; d < 3; ++d)
                v[a][d] += 5 * drift[d];
        }
        for (int c = 0; c < 3; ++c)
        {
            const double impulse = 15 * uniform(engine);
            for (int d = 0; d < 3; ++d)
            {
                v[pairs[c][0]][d] += impulse / mass[pairs[c][0]] * bond[c][d];
                v[pairs[c][1]][d] -= impulse / mass[pairs[c][1]] * bond[c][d];
            }
        }
        for (int a = 0; a < 3; ++a)
        {
            const int i = 3 * w + a;
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_mass)[i] = mass[a];
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                f.span(key)[i] = 12 + 8 * origin[d] + r[a][d];
                ++d;
            }
            d = 0;
            for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
                f.span(key)[i] = v[a][d++];
        }
    }
    f.rebuild_tag_index(0, 3 * waters);
    return f;
}

/// One launch of the velocity solve on the waters of `f`.
void project_velocities(cpu::Frame& f)
{
    atv_test::dynamics::StreamDeviceInput input(f);
    const cuda::geom_t cell[9] = {24, 0, 0, 0, 24, 0, 0, 0, 24};
    input.context.host_box.assign_cell(cell);
    cuda::md::FixSettle fix(.002, kOH, kHH);
    for (int w = 0; 3 * w < f.nlocal(); ++w)
        fix.add_water(3 * w + 1, 3 * w + 2, 3 * w + 3);
    fix.build({input.context, input.frame});
    fix.launch({input.context, input.frame, slot_of(md::Phase::final_integrate), 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    fix.destroy({input.context, input.frame});
    cuda::to_cpu(input.frame, f);
}

void check_coincident_pair(double hh, int moving, double speed)
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(24);
    constexpr double oh = 0.9572;
    const double drift = moving == 0 ? 0.016 : 0;
    for (int i = 0; i < 3; ++i)
    {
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
    sim.set_evaluator(cuda::PairLJCut{std::vector<LJTypeCoeff>{{1, 1, 0.1521, 3.1507}}, 8.5});
    cuda::md::FixSettle fix(1, oh, hh);
    fix.add_water(1, 2, 3);
    sim.set_observer(std::move(fix));
    sim.build();
    sim.run(f, 1);
    const int first = (moving + 1) % 3;
    const int second = (moving + 2) % 3;
    for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
    {
        const auto v = f.span(key);
        EXPECT_EQ(v[first], v[second]);
        if (speed == 0)
            EXPECT_EQ(v[moving], v[first]);
    }
    if (speed != 0)
    {
        const auto vz = f.span(kAtom_vz);
        if (moving == 0)
        {
            EXPECT_NEAR(vz[0] - vz[1], speed, std::nextafter(drift, 1.) - drift);
        }
        else
        {
            EXPECT_NEAR(vz[moving] - vz[0], speed, 1e-9 * speed);
            EXPECT_NEAR(15.9994 * vz[0] + 1.008 * (vz[1] + vz[2]), 1.008 * speed, 1e-9 * speed);
        }
    }
}
} // namespace

#ifndef ATV_CUDA_PRECISION_SINGLE
TEST(FixSettle, LaunchAcceptsPairsThatHardlyMoveAfterALargeImpulse)
{
    // The velocity limit is 1e-8 of the relative speed, 4e-14 A/ps here. A
    // solve with 48 bits leaves about 1e-13 A/ps of the 20 A/ps it removes,
    // the FP64 solve less than 1e-14.
    constexpr int waters = 600;
    constexpr double speed = 4e-6;
    auto f = slow_pairs(waters, speed);
    ASSERT_NO_THROW(project_velocities(f));
    constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int w = 0; w < waters; ++w)
    {
        for (int c = 0; c < 3; ++c)
        {
            const int i = 3 * w + pairs[c][0];
            const int j = 3 * w + pairs[c][1];
            const double r[3] = {f.span(kAtom_x)[i] - f.span(kAtom_x)[j], f.span(kAtom_y)[i] - f.span(kAtom_y)[j],
                                 f.span(kAtom_z)[i] - f.span(kAtom_z)[j]};
            const double u[3] = {f.span(kAtom_vx)[i] - f.span(kAtom_vx)[j], f.span(kAtom_vy)[i] - f.span(kAtom_vy)[j],
                                 f.span(kAtom_vz)[i] - f.span(kAtom_vz)[j]};
            const double along = (r[0] * u[0] + r[1] * u[1] + r[2] * u[2]) / std::hypot(r[0], r[1], r[2]);
            const double left = std::hypot(u[0], u[1], u[2]);
            EXPECT_LT(std::abs(along), 1e-8 * left) << w << ' ' << c;
            // The impulses leave the rotation as it was.
            if (c == w % 3)
                EXPECT_NEAR(left, speed, 1e-6 * speed) << w;
        }
    }
}

TEST(FixSettle, LaunchRaisesConstraintFaultOnCorruptedVelocity)
{
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
    {
        auto f = slow_pairs(40, 1);
        f.span(kAtom_vy)[61] = bad;
        EXPECT_THROW(project_velocities(f), std::runtime_error) << bad;
    }
}
#endif

TEST(FixSettle, LaunchPreservesCommonVelocityUnderTranslation) { check_coincident_pair(1.5139006545273224, 0, 0); }

#ifndef ATV_CUDA_PRECISION_SINGLE
TEST(FixSettle, LaunchPreservesSlowRotationAboutHydrogenAxis)
{
    // 1e-11 rad/fs about H–H. The oxygen speed increment is below one
    // float ulp of the drift, so this requires double-precision velocities.
    constexpr double hh = 1.5139;
    check_coincident_pair(hh, 0, 1e-11 * std::sqrt(0.9572 * 0.9572 - hh * hh / 4));
}

TEST(FixSettle, LaunchPreservesSlowRotationAboutEitherOHBond)
{
    for (int hydrogen : {1, 2})
    {
        SCOPED_TRACE(hydrogen);
        check_coincident_pair(1.5139, hydrogen, 1e-11);
    }
}
#endif
