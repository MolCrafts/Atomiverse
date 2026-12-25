#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/gasteiger.cuh"
#include <gtest/gtest.h>

using namespace ATV;

TEST(GasteigerCharges, LaunchTransfersChargeToFluorine) {
    cpu::Frame frame(2);
    auto types = frame.span(kAtom_type);
    types[0] = cpu::semiempirical::GasteigerCharges::type_id("h");
    types[1] = cpu::semiempirical::GasteigerCharges::type_id("f");
    frame.rebuild_tag_index(0, 2);
    const auto tags = frame.span(kAtom_tag);
    frame.add_bond(tags[1], tags[0], 0);

    ATV::cuda::Evaluate driver;
    driver.set_evaluator(ATV::cuda::semiempirical::GasteigerCharges{});
    driver.build();
    driver.run(frame);
    const auto q = frame.span(kAtom_charge);
    EXPECT_GT(q[0], 0);
    EXPECT_EQ(q[0], -q[1]);
}
