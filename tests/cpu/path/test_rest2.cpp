#include "atomiverse/cpu/path/rest2.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::path::kAtomSolute;

namespace {
class Rest2 : public ::testing::Test {
  protected:
    cpu::Frame f{2};
    cpu::path::Rest2 h{300, 0, 1, 5, 1, 2, 1};
    void SetUp() override {
        f.box = cpu::Box::cubic(20);
        f.block("atoms").insert("solute", {ColDType::Int, 1, ColGroup::Core, 0,
                                           kColNone, kDynamicFieldId});
        for (int i = 0; i < 2; ++i) {
            f.span(kAtom_tag)[i] = i + 3;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = 1;
            f.span(kAtomSolute)[i] = i;
        }
        f.span(kAtom_x)[1] = 2;
        f.rebuild_tag_index(0, 2);
    }
};
} // namespace
TEST_F(Rest2, EvaluateRechecksMotionAndChargeInsideSkin) {
    EXPECT_DOUBLE_EQ(h.evaluate(f, 1), 0.5);
    f.span(kAtom_x)[1] = 2.0625;
    f.span(kAtom_charge)[1] = -2;
    EXPECT_DOUBLE_EQ(h.evaluate(f, 0.25), -1 / 2.0625);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -1 / (2.0625 * 2.0625));
    f.span(kAtom_x)[1] = 19;
    EXPECT_DOUBLE_EQ(h.evaluate(f, 1), -2);
}
TEST_F(Rest2, ConstructorRejectsInvalidParameters) {
    EXPECT_THROW(cpu::path::Rest2(0, 0, 1, 5, 1, 2, 1), std::invalid_argument);
    EXPECT_THROW(cpu::path::Rest2(300, 0, 1, NAN, 1, 2, 1),
                 std::invalid_argument);
}
TEST_F(Rest2, EvaluateScalesChannelsAndExcludesBondedPairs) {
    EXPECT_DOUBLE_EQ(h.evaluate(f, 1), 0.5);
    for (int i : {0, 1})
        for (int j : {0, 1}) {
            f.span(kAtomSolute)[0] = i;
            f.span(kAtomSolute)[1] = j;
            double w = std::ldexp(1., -i - j);
            EXPECT_DOUBLE_EQ(h.evaluate(f, 0.25), 0.5 * w);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -0.25 * w);
            EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0.5 * w);
        }
    f.add_bond(3, 4, 1);
    EXPECT_DOUBLE_EQ(h.evaluate(f, 0.25), 0.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0.5);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -1.);
}
TEST_F(Rest2, EvaluateRejectsInvalidScaleOrMembership) {
    EXPECT_THROW(h.evaluate(f, 0), std::invalid_argument);
    f.span(kAtomSolute)[0] = 2;
    EXPECT_THROW(h.evaluate(f, 1), std::invalid_argument);
    f.block("atoms").erase("solute");
    EXPECT_THROW(h.evaluate(f, 1), std::invalid_argument);
}
TEST_F(Rest2, AttemptRejectsIncompatibleInputsBeforePublishing) {
    auto g = f;
    f.meta.get(kEnergy) = 7;
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 1), std::invalid_argument);
    g.span(kAtomSolute)[0] = 1;
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    g = f;
    g.span(kAtom_tag)[1] = 3;
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    g = f;
    g.box = cpu::Box::cubic(21);
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    g = f;
    g.add_bond(3, 4, 1);
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 7);
}
TEST_F(Rest2, AttemptUsesStrictBoundaryAndSwapsByTag) {
    auto g = f;
    std::swap(g.span(kAtom_tag)[0], g.span(kAtom_tag)[1]);
    std::swap(g.span(kAtomSolute)[0], g.span(kAtomSolute)[1]);
    g.span(kAtom_x)[0] = 1;
    g.span(kAtom_x)[1] = 0;
    g.span(kAtom_vy)[0] = 7;
    g.span(kAtom_image)(0, 2) = -3;
    auto d = h.attempt(f, g, 1, 0.25, 0.9);
    ASSERT_FALSE(d.accepted);
    ASSERT_GT(d.probability, 0);
    EXPECT_FALSE(h.attempt(f, g, 1, 0.25, d.probability).accepted);
    EXPECT_EQ(f.span(kAtom_x)[1], 2);
    EXPECT_EQ(f.span(kAtom_vy)[1], 0);
    EXPECT_TRUE(h.attempt(f, g, 1, 0.25, 0).accepted);
    EXPECT_EQ(f.span(kAtom_x)[1], 1);
    EXPECT_EQ(f.span(kAtom_vy)[1], 7);
    EXPECT_EQ(f.span(kAtom_image)(1, 2), -3);
    EXPECT_EQ(g.span(kAtom_image)(0, 2), 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 1);
    EXPECT_EQ(g.span(kAtom_fx)[0], 0.125);
}
TEST_F(Rest2, AttemptChecksCutoffOnBothSidesOfVerletRebuild) {
    // The first pair is outside the cutoff. The second is inside, either
    // from the skin of the original list or after a full rebuild.
    for (double distance : {5.03125, 6.0}) {
        f.span(kAtom_x)[1] = distance;
        auto g = f;
        g.span(kAtom_x)[1] = 4.96875;
        const double inv = 1.0 / 4.96875;
        auto d = h.attempt(f, g, 1, 0.25, 0.99);
        ASSERT_FALSE(d.accepted);
        EXPECT_EQ(d.ui_x, 0);
        EXPECT_EQ(d.uj_x, 0);
        EXPECT_DOUBLE_EQ(d.ui_y, inv);
        EXPECT_DOUBLE_EQ(d.uj_y, 0.5 * inv);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        EXPECT_DOUBLE_EQ(g.span(kAtom_fx)[1], 0.5 * inv * inv);
        EXPECT_DOUBLE_EQ(g.meta.get(kStress)[0], 0.5 * inv);
    }
}
