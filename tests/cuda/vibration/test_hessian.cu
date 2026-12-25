#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/vibration/hessian.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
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
} // namespace
