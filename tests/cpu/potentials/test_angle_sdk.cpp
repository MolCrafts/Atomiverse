#include "atomiverse/cpu/potentials/angle_sdk.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
using cpu::AngleSDK;

TEST(AngleSDK, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(AngleSDK({1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(AngleSDK({1}, {1}, {}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(AngleSDK({1}, {1}, {}, {NAN}), std::invalid_argument);
    EXPECT_THROW(AngleSDK({1}, {1}, {{{0, 0}, {"lj6_3", 1, 1}}}),
                 std::invalid_argument);
    EXPECT_THROW(AngleSDK({1}, {1}, {{{0, 0}, {"lj9_6", 1, 0}}}),
                 std::invalid_argument);
    EXPECT_THROW(AngleSDK({1}, {1}, {{{0, 0}, {"lj9_6", 1, 1e100}}}),
                 std::invalid_argument);
    EXPECT_THROW(
        AngleSDK({1}, {1},
                 {{{0, 0}, {"lj9_6", 1, 1}}, {{1, 1}, {"lj9_6", 1, 1}}}),
        std::invalid_argument);
}

TEST(AngleSDK, LaunchReadsCurrentTypesDespiteSpecialExclusions) {
    auto f = atv_test::potentials::four_atom_chain();
    f.add_angle(0, 1, 2, 0);
    cpu::Context ctx;
    AngleSDK angle({0}, {0},
                   {{{0, 0}, {"lj12_6", 1, 1}},
                    {{1, 0}, {"lj12_6", 1, 3}},
                    {{1, 1}, {"lj9_6", 2, 3}}});
    angle.build({ctx, f});
    f.meta.get(kStress).fill(0);
    angle.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergy), 0);
    f.span(kAtom_type)[2] = 1;
    angle.launch({ctx, f, 1, 0, true, false});
    EXPECT_NEAR(f.meta.get(kEnergyAngle), 1, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -8, 1e-13);
    EXPECT_EQ(f.meta.get(kStress)[0], 0);
    f.span(kAtom_type)[0] = 1;
    angle.launch({ctx, f, 2, 0, false, true});
    EXPECT_NEAR(f.meta.get(kEnergy), 3, 1e-14);
    EXPECT_NEAR(f.meta.get(kStress)[0], 40.5, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -8, 1e-13);
    f.span(kAtom_type)[2] = -1;
    EXPECT_THROW(angle.launch({ctx, f, 3, 0}), std::runtime_error);
}

TEST(AngleSDK, LaunchRejectsSingularActiveTerms) {
    auto f = atv_test::potentials::four_atom_chain();
    f.add_angle(0, 1, 2, 0);
    cpu::Context ctx;
    AngleSDK angle({1}, {1}, {{{0, 0}, {"lj12_6", 1, 1}}});
    angle.build({ctx, f});
    auto x = f.span(kAtom_x);
    x[0] = x[1];
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
    x[0] = 0;
    x[2] = x[1];
    EXPECT_THROW(angle.launch({ctx, f, 1, 0}), std::runtime_error);
    x[2] = x[0];
    EXPECT_THROW(angle.launch({ctx, f, 2, 0, false, false}),
                 std::runtime_error);
}

TEST(AngleSDK, LaunchSkipsSingularInactiveTerms) {
    auto f = atv_test::potentials::four_atom_chain();
    f.add_angle(0, 1, 2, 0);
    cpu::Context ctx;
    AngleSDK angle({0, 1}, {1, 1}, {{{0, 0}, {"lj12_6", 0, 1}}});
    angle.build({ctx, f});
    f.span(kAtom_x)[0] = f.span(kAtom_x)[2] = f.span(kAtom_x)[1];
    angle.launch({ctx, f, 0, 0});
    EXPECT_EQ(f.meta.get(kEnergyAngle), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(AngleSDK, LaunchExcludesMinimumAndBeyond) {
    auto f = atv_test::potentials::four_atom_chain();
    f.add_angle(0, 1, 2, 0);
    cpu::Context ctx;
    const double sigma = std::pow(2., -1. / 6);
    AngleSDK angle({0}, {0}, {{{0, 0}, {"lj12_6", 1, sigma}}});
    angle.build({ctx, f});
    for (double r : {1., 1.125}) {
        f.span(kAtom_x)[2] = r;
        angle.launch({ctx, f, 0, 0});
        EXPECT_EQ(f.meta.get(kEnergyAngle), 0);
        EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    }
}

TEST(AngleSDK, LaunchRefreshesRowsAndRejectsInvalidAngleType) {
    auto f = atv_test::potentials::four_atom_chain();
    f.add_angle(0, 1, 2, 0);
    cpu::Context ctx;
    AngleSDK angle({0}, {0}, {{{0, 0}, {"lj12_6", 1, 3}}});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0});
    std::swap(f.span(kAtom_tag)[2], f.span(kAtom_tag)[3]);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 4);
    angle.launch({ctx, f, 1, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), 1, 1e-14);
    f.span(kAtom_angle_type)(1, 0) = 1;
    f.clear_tag_index();
    f.rebuild_tag_index(0, 4);
    EXPECT_THROW(angle.launch({ctx, f, 2, 0}), std::runtime_error);
}
} // namespace
