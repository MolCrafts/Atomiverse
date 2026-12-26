#include "../../cpu/semiempirical/gasteiger_helpers.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/gasteiger.cuh"
#include <cmath>
#include <gtest/gtest.h>

using namespace ATV;

TEST(GasteigerCharges, LaunchTransfersChargeToFluorine) {
    cpu::Frame frame(2);
    auto types = frame.span(kAtom_type);
    types[0] = cpu::semiempirical::GasteigerCharges::type_id("h");
    types[1] = cpu::semiempirical::GasteigerCharges::type_id("f");
    frame.span(kAtom_tag)[0] = 37;
    frame.span(kAtom_tag)[1] = 11;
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

TEST(GasteigerCharges, LaunchMatchesCpuOnFullAndPartialBlocks) {
    using cpu::semiempirical::GasteigerCharges;
    // A terminal fluorine breaks symmetry on 2048 and 2051 atom chains.
    for (int carbons : {682, 683}) {
        const int n = 3 * carbons + 2;
        SCOPED_TRACE(n);
        cpu::Frame frame(n);
        auto tags = frame.span(kAtom_tag);
        for (int i = 0; i < n; ++i)
            tags[i] = i + 1;
        frame.rebuild_tag_index(0, n);
        auto types = frame.span(kAtom_type);
        for (int i = 0; i < n; ++i)
            types[i] = GasteigerCharges::type_id(i < carbons  ? "c3"
                                                 : i == n - 1 ? "f"
                                                              : "h");
        int hydrogen = carbons + 1;
        for (int carbon = 1; carbon <= carbons; ++carbon) {
            if (carbon > 1)
                frame.add_bond(carbon - 1, carbon, 0);
            frame.add_bond(carbon, hydrogen++, 0);
            frame.add_bond(carbon, hydrogen++, 0);
        }
        frame.add_bond(1, n - 1, 0);
        frame.add_bond(carbons, n, 0);

        cpu::Frame reference(frame);
        cpu::Evaluate host;
        host.set_evaluator(GasteigerCharges{});
        host.build();
        host.run(reference);
        ATV::cuda::Evaluate device;
        device.set_evaluator(ATV::cuda::semiempirical::GasteigerCharges{});
        device.build();
        device.run(frame);
        const auto expected = reference.span(kAtom_charge);
        const auto actual = frame.span(kAtom_charge);
        ASSERT_LT(expected[n - 1], 0);
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(actual[i], expected[i], 1e-9 * std::abs(expected[i]))
                << i;
    }
}

TEST(GasteigerCharges, LaunchResolvesReorderedAtomsAfterBondChange) {
    atv_test::check_gasteiger_reorder<
        ATV::cuda::Evaluate, ATV::cuda::semiempirical::GasteigerCharges>();
}
