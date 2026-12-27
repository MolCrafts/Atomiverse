#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
namespace gpu = ATV::cuda;
constexpr bool fp64 = sizeof(gpu::force_t) == 8;
constexpr double tolerance = fp64 ? 1e-12 : 5e-6;

TEST(ProjectedGradient, ConstructorRejectsInvalidTargets) {
    EXPECT_THROW((gpu::minimizer::ProjectedGradient({{1, -2}}, 1)),
                 std::invalid_argument);
}

TEST(DistanceConverged, ConstructorRejectsZeroThreshold) {
    EXPECT_THROW((gpu::minimizer::DistanceConverged(0)), std::invalid_argument);
}

TEST(ProjectedGradient, LaunchMatchesCpuTangentOnDimerChainAndSparseTree) {
    for (int n : {2, 3, 32, 161, 257}) {
        const bool star = n == 257;
        cpu::Frame f(n + 1);
        f.box = cpu::Box::cubic(400);
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
        for (int i = 0; i <= n; ++i) {
            f.span(kAtom_tag)[i] = 3 * i + 1;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_x)[i] =
                i == n ? 1
                       : 2 + (n > 128 ? 2.0 : 2.125) * (star ? int(i != 0) : i);
            f.span(kAtom_y)[i] = i == n ? 3 : 2;
            f.span(minimizer::kAtomFixed)[i] = i == n;
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, n + 1);
        for (int i = 1; i < n; ++i)
            f.add_bond(star ? 1 : 3 * i - 2, 3 * i + 1, 1);
        f.add_bond(1, 3 * n + 1, 0);
        f.build_special_list();
        auto device = f;
        cpu::minimizer::Minimize cpu_driver;
        gpu::minimizer::Minimize gpu_driver;
        cpu_driver.set_units("metal");
        gpu_driver.set_units("metal");
        cpu_driver.set_optimizer(
            cpu::minimizer::ProjectedGradient({{1, 2}}, 0.1, 0.2, tolerance));
        gpu_driver.set_optimizer(
            gpu::minimizer::ProjectedGradient({{1, 2}}, 0.1, 0.2, tolerance));
        cpu_driver.set_evaluator(cpu::BondHarmonic{{0.5, 0}, {0, 0}});
        gpu_driver.set_evaluator(gpu::BondHarmonic{{0.5, 0}, {0, 0}});
        cpu_driver.add_criterion(
            cpu::minimizer::DistanceConverged(1e-6, tolerance));
        gpu_driver.add_criterion(
            gpu::minimizer::DistanceConverged(1e-6, tolerance));
        cpu_driver.build();
        gpu_driver.build();
        cpu_driver.run(f, 0);
        gpu_driver.run(device, 0);
        auto compare = [](double a, double b) {
            EXPECT_NEAR(a, b,
                        fp64
                            ? (std::abs(a) < 1e-10 ? 1e-10 : 1e-9 * std::abs(a))
                            : 2e-4);
        };
        compare(f.meta.get(kEnergy), device.meta.get(kEnergy));
        for (int d = 0; d < 6; ++d)
            compare(f.meta.get(kStress)[d], device.meta.get(kStress)[d]);
        for (int i = 0; i <= n; ++i) {
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                compare(f.span(key)[i], device.span(key)[i]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                compare(f.span(key)[i], device.span(key)[i]);
            for (auto key :
                 {minimizer::kDistanceReaction, minimizer::kProjectedGradient})
                for (int d = 0; d < 3; ++d)
                    compare(f.span(key)(i, d), device.span(key)(i, d));
        }
    }
}

TEST(ProjectedGradient, LaunchRestoresPhysicalStateAfterRejectedTrial) {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(32);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                      kColNone, kDynamicFieldId});
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = 4 + 2 * i;
        f.span(kAtom_image)(i, 0) = i + 1;
        f.span(minimizer::kAtomFixed)[i] = i == 2;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    f.add_bond(1, 2, 1);
    f.add_bond(2, 3, 0);
    f.build_special_list();
    gpu::minimizer::Minimize driver;
    driver.set_units("metal");
    // A scale of 6 translates both mobile atoms by 6. The tether
    // stretches from 2 to 4, so the sole trial must be rejected.
    driver.set_optimizer(
        gpu::minimizer::ProjectedGradient({{1, 2}}, 6, 8, tolerance, 32, 1));
    driver.set_evaluator(gpu::BondHarmonic{{0.5, 0}, {0, 0}});
    driver.add_criterion(gpu::minimizer::DistanceConverged(1e-6, tolerance));
    driver.build();
    EXPECT_EQ(driver.run(f, 3), 1);
    EXPECT_FALSE(driver.converged());
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 2);
    EXPECT_NEAR(f.meta.get(kStress)[0], -6, 1e-6);
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(f.span(kAtom_x)[i], 4 + 2 * i);
        EXPECT_EQ(f.span(kAtom_image)(i, 0), i + 1);
        EXPECT_NEAR(f.span(kAtom_fx)[i], i == 0 ? 0 : i == 1 ? 2 : -2, 1e-6);
        EXPECT_NEAR(f.span(minimizer::kDistanceReaction)(i, 0),
                    i == 0   ? 1
                    : i == 1 ? -1
                             : 0,
                    1e-6);
    }
}
TEST(ProjectedGradient, SetupOutputIncludesLatePeriodicPair) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(16);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_x)[i] = i ? 15.5 : 0.5;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    f.add_bond(1, 2, 1);
    f.build_special_list();
    gpu::minimizer::Minimize opt;
    opt.set_units("lj");
    opt.on(minimizer::Phase::force).add(gpu::PairLJCut{1, 1, 2.5}, 150);
    opt.set_neighbor(gpu::NeighborList{2.5, 0.3});
    opt.set_optimizer(gpu::minimizer::ProjectedGradient({{1, 1}}, 0.1));
    opt.add_criterion(gpu::minimizer::DistanceConverged(1e-10));
    opt.build();
    EXPECT_EQ(opt.run(f, 0), 0);
    constexpr double bound = fp64 ? 1e-10 : 2e-4;
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(f.span(kAtom_fx)[i], i ? -24 : 24, bound);
        EXPECT_NEAR(f.span(minimizer::kDistanceReaction)(i, 0), i ? 24 : -24,
                    bound);
        EXPECT_NEAR(f.span(minimizer::kProjectedGradient)(i, 0), 0, 1e-10);
    }
    EXPECT_NEAR(f.meta.get(kStress)[0], 0, bound);
    EXPECT_NEAR(f.span(kAtom_fx)[0]
                    + f.span(minimizer::kDistanceReaction)(0, 0),
                0, 1e-10);
}
} // namespace
