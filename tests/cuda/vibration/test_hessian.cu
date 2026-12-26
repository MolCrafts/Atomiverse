#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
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

#ifdef ATV_HAS_NEIGHBOR
TEST(Hessian, RunPreservesRowsAcrossTileRebuilds) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(24);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_tag)[i] = 2 - i;
        frame.span(kAtom_atomic_number)[i] = i ? 8 : 6;
        frame.span(kAtom_mass)[i] = 10;
    }
    frame.span(kAtom_x)[1] = 1.2;
    frame.span(kAtom_y)[1] = 1.6;
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 2);
    constexpr double skin = 0.0005; // Each displacement exceeds half the skin.
    constexpr double sigma = 1.85;
    cpu::vib::Hessian host(298.15, 1.01325, 1, 1, "", "");
    host.set_neighbor(cpu::md::NeighborList<>{6, skin}.set_atom_sort(1));
    host.set_evaluator(cpu::PairLJCut{0.03, sigma, 6});
    host.build();
    auto expected = host.run(frame);
    ATV::cuda::vib::Hessian device;
    device.set_evaluator(ATV::cuda::PairLJCut{0.03, sigma, 6});
    EXPECT_THROW(device.build(), std::runtime_error);
    {
        ATV::cuda::vib::Hessian short_list;
        short_list.set_evaluator(ATV::cuda::PairLJCut{0.02, sigma, 7});
        short_list.set_neighbor(ATV::cuda::NeighborList{6, skin});
        short_list.set_evaluator(ATV::cuda::PairLJCut{0.03, sigma, 6});
        EXPECT_THROW(short_list.build(), std::invalid_argument);
    }
    device.set_neighbor(ATV::cuda::NeighborList{6, skin});
    auto actual = device.run(frame);
    // FP32 force arithmetic loses precision in both LJ and the difference.
    constexpr double rel = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 1e-3;
    ASSERT_EQ(actual.frequencies.size(), 1u);
    EXPECT_NEAR(actual.frequencies(0), expected.frequencies(0),
                rel * std::abs(expected.frequencies(0)));
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            EXPECT_NEAR(actual.hessian(i, j), expected.hessian(i, j),
                        1e-12 + rel * std::abs(expected.hessian(i, j)));
}
#endif
} // namespace
