#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
namespace gpu = ATV::cuda;
constexpr bool fp64 = sizeof(gpu::force_t) == 8;
constexpr double tolerance = fp64 ? 1e-12 : 5e-6;

TEST(ProjectedGradient, ConstructorRejectsInvalidTargets) {
    EXPECT_THROW((gpu::minimizer::ProjectedGradient({{1, -2}}, 1)),
                 std::invalid_argument);
    EXPECT_THROW((gpu::minimizer::DistanceConverged(0)), std::invalid_argument);
}

TEST(ProjectedGradient, LaunchMatchesCpuTangentOnDimerChainAndSparseTree) {
    for (int n : {2, 3, 32}) {
        cpu::Frame f(n + 1);
        f.box = cpu::Box::cubic(100);
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
        for (int i = 0; i <= n; ++i) {
            f.span(kAtom_tag)[i] = 3 * i + 1;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_x)[i] = i == n ? 1 : 2 + 2.125 * i;
            f.span(kAtom_y)[i] = i == n ? 3 : 2;
            f.span(minimizer::kAtomFixed)[i] = i == n;
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, n + 1);
        for (int i = 1; i < n; ++i)
            f.add_bond(3 * i - 2, 3 * i + 1, 1);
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
} // namespace
