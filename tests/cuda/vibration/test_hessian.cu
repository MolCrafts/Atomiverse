#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif
#include <gtest/gtest.h>

namespace {
using namespace ATV;
TEST(Hessian, BuildRejectsUnsupportedForcesAndEarlyEvaluation) {
    ATV::cuda::vib::Hessian unsupported;
    unsupported.set_evaluator(ATV::cuda::BondFene{{1}, {2}});
    EXPECT_THROW(unsupported.build(), std::invalid_argument);

    ATV::cuda::vib::Hessian early;
    early.on(vib::Phase::force).add(ATV::cuda::BondHarmonic{{1}, {2}}, -999);
    EXPECT_THROW(early.build(), std::invalid_argument);
}

TEST(Hessian, RunMatchesCpuForUnstableStretch) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = 2 - i;
        frame.span(kAtom_atomic_number)[i] = i ? 8 : 1;
        frame.span(kAtom_mass)[i] = 10;
    }
    frame.span(kAtom_z)[1] = 1;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(2, 1, 0);
    frame.build_special_list();
    cpu::vib::Hessian host(298.15, 1.01325, 1, 1, "", "");
    host.on(vib::Phase::force).add(cpu::BondHarmonic{{-2}, {0}});
    host.build();
    auto expected = host.run(frame);
    ATV::cuda::vib::Hessian device;
    // FP32 primary coordinates at 1 Å lose up to one ulp per 0.001 Å step.
    constexpr double rel = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 2e-4;
    // Run without an explicit build, then change the force plan.
    device.set_evaluator(ATV::cuda::BondHarmonic{{-1}, {0}});
    auto first = device.run(frame);
    ASSERT_EQ(first.frequencies.size(), 1u);
    EXPECT_NEAR(first.hessian(2, 2), -2.0, 2 * rel);
    device.set_evaluator(ATV::cuda::BondHarmonic{{-1}, {0}});
    auto actual = device.run(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_z)[1], 1);
    EXPECT_TRUE(actual.is_linear);
    EXPECT_EQ(actual.n_imaginary, 1);
    EXPECT_EQ(actual.zpe, 0);
    EXPECT_EQ(actual.s_vib, 0);
    EXPECT_NEAR(actual.g_thermal, expected.g_thermal,
                1e-9 * std::abs(expected.g_thermal));
    ASSERT_EQ(actual.frequencies.size(), 1u);
    EXPECT_NEAR(actual.frequencies(0), expected.frequencies(0),
                rel * std::abs(expected.frequencies(0)));
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            EXPECT_NEAR(actual.hessian(i, j), expected.hessian(i, j),
                        1e-12 + rel * std::abs(expected.hessian(i, j)));
            EXPECT_NEAR(actual.normal_modes(i, 0) * actual.normal_modes(j, 0),
                        expected.normal_modes(i, 0)
                            * expected.normal_modes(j, 0),
                        1e-9);
        }
}

#if !defined(ATV_CUDA_PRECISION_MIXED) && !defined(ATV_CUDA_PRECISION_SINGLE)
TEST(Hessian, RunResolvesSoftModesOfEquilibriumAngle) {
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(24);
    constexpr int species[] = {6, 8, 1};
    constexpr double xyz[][3] = {{6.2, 6.6, 5}, {5, 5, 5}, {3.4, 5, 6.2}};
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_tag)[i] = 16 - 3 * i;
        frame.span(kAtom_atomic_number)[i] = species[i];
        frame.span(kAtom_mass)[i] = 10;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 3);
    frame.ensure_bonded_storage();
    frame.add_angle(16, 13, 10, 0);
    frame.build_special_list();

    // Only the bend is stiff. Both soft curvatures come from the FD stencil.
    constexpr double theta = 2.0714510391994847;
    cpu::vib::Hessian host(298.15, 1.01325, 1, 1, "", "");
    host.on(vib::Phase::force).add(cpu::AngleHarmonic{{0.65}, {theta}});
    host.build();
    auto expected = host.run(frame);
    ATV::cuda::vib::Hessian device;
    device.set_evaluator(ATV::cuda::AngleHarmonic{{0.65}, {theta}});
    auto actual = device.run(frame);
    ASSERT_EQ(actual.frequencies.size(), 3u);
    ASSERT_EQ(expected.frequencies.size(), 3u);
    for (int i = 0; i < 2; ++i) {
        ASSERT_GT(expected.frequencies(i), 0);
        EXPECT_NEAR(actual.frequencies(i), expected.frequencies(i),
                    1e-9 * expected.frequencies(i));
    }
}
#endif

TEST(Hessian, RunMatchesCpuThermalCorrectionsForTripletOxygen) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = 8;
        frame.span(kAtom_mass)[i] = 16;
    }
    frame.span(kAtom_z)[1] = 1;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(1, 2, 0);
    frame.build_special_list();

    cpu::vib::Hessian host(350, 2.5, 3, 2, "", "");
    host.on(vib::Phase::force).add(cpu::BondHarmonic{{2}, {0}});
    host.build();
    auto expected = host.run(frame);
    ATV::cuda::vib::Hessian device(350, 2.5, 3, 2);
    device.set_evaluator(ATV::cuda::BondHarmonic{{2}, {0}});
    auto actual = device.run(frame);
    using Result = cpu::vib::HessianResult;
    constexpr double rel = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 2e-4;
    for (auto field :
         {&Result::zpe, &Result::u_tot, &Result::h_tot, &Result::s_elec,
          &Result::s_trans, &Result::s_rot, &Result::s_vib, &Result::s_tot,
          &Result::g_tot, &Result::g_thermal})
        EXPECT_NEAR(actual.*field, expected.*field,
                    rel * std::abs(expected.*field));
}

#ifdef ATV_HAS_NEIGHBOR
TEST(Hessian, BuildRejectsMissingOrUndersizedNeighborList) {
    ATV::cuda::vib::Hessian missing;
    missing.set_evaluator(ATV::cuda::PairLJCut{0.03, 1.85, 6});
    EXPECT_THROW(missing.build(), std::runtime_error);

    // The list must cover the largest cutoff even when it is added first.
    ATV::cuda::vib::Hessian short_list;
    short_list.set_evaluator(ATV::cuda::PairLJCut{0.02, 1.85, 7});
    short_list.set_neighbor(ATV::cuda::NeighborList{6, 0.0005});
    short_list.set_evaluator(ATV::cuda::PairLJCut{0.03, 1.85, 6});
    EXPECT_THROW(short_list.build(), std::invalid_argument);
}
#endif
} // namespace
