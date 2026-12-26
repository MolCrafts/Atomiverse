#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include "gasteiger_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::semiempirical::GasteigerCharges;

TEST(GasteigerCharges, TypeIdRejectsUnknownLabel) {
    EXPECT_THROW(GasteigerCharges::type_id("DU"), std::invalid_argument);
}

TEST(GasteigerCharges, LaunchWritesChargesByBondTag) {
    cpu::Frame frame(5);
    for (int i = 0; i < 5; ++i) {
        frame.span(kAtom_tag)[i] = 17 - 2 * i;
        frame.span(kAtom_type)[i] =
            GasteigerCharges::type_id(i == 2 ? "c3" : "h");
    }
    frame.rebuild_tag_index(0, 5);
    for (int i : {0, 1, 3, 4})
        frame.add_bond(13, 17 - 2 * i, 0);
    cpu::Evaluate driver;
    driver.set_evaluator(GasteigerCharges{});
    driver.build();
    driver.run(frame);
    const auto q = frame.span(kAtom_charge);
    EXPECT_LT(q[2], 0);
    for (int i : {0, 1, 3, 4})
        EXPECT_NEAR(q[i], -q[2] / 4, 1e-14);
}

TEST(GasteigerCharges, LaunchResolvesReorderedAtomsAfterBondChange) {
    atv_test::check_gasteiger_reorder<
        ATV::cpu::Evaluate, ATV::cpu::semiempirical::GasteigerCharges>();
}
