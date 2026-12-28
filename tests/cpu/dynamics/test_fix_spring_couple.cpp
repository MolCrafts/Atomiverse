#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_spring_couple.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include <gtest/gtest.h>
using namespace ATV;

class FixSpringCouple : public testing::Test {
  protected:
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::md::FixSpringCouple spring{2, 1, 2, {0, std::nullopt, 0}, 1};
    void SetUp() override {
        f.box = cpu::Box::cubic(10);
        f.block("atoms").insert("group_mask",
                                {ColDType::Int, 1, ColGroup::Core, 0,
                                 kColMigrate, kDynamicFieldId});
        for (int i = 0; i < 2; ++i) {
            f.span(cpu::kAtomGroupMask)[i] = i + 1;
            f.span(kAtom_mass)[i] = i + 1;
        }
        f.span(kAtom_x)[1] = 3;
        spring.build({ctx, f});
    }
};
TEST_F(FixSpringCouple, ConstructorRejectsInvalidParameters) {
    EXPECT_THROW((cpu::md::FixSpringCouple{1, 1, 1, {}}),
                 std::invalid_argument);
    EXPECT_THROW((cpu::md::FixSpringCouple{1, 1, 3, {}}),
                 std::invalid_argument);
    EXPECT_THROW((cpu::md::FixSpringCouple{1, 1, 2, {}, -1}),
                 std::invalid_argument);
    EXPECT_THROW((cpu::md::FixSpringCouple{0, 1, 2, {}}),
                 std::invalid_argument);
}
TEST_F(FixSpringCouple, BuildRequiresGroupMask) {

    f.block("atoms").erase("group_mask");

    EXPECT_THROW(spring.build({ctx, f}), std::invalid_argument);
}

TEST_F(FixSpringCouple, InitializeForcesAccumulatesWithoutVirial) {
    f.span(kAtom_fx)[0] = 7;
    f.meta.get(kEnergy) = 3;
    f.meta.get(kStress)[0] = 9;
    spring.initialize_forces({ctx, f, 0, 0});
    EXPECT_EQ(f.span(kAtom_fx)[0], 11);
    EXPECT_EQ(f.span(kAtom_fx)[1], -4);
    EXPECT_EQ(f.meta.get(kEnergy), 7);
    EXPECT_EQ(f.meta.get(kStress)[0], 9);
}
TEST_F(FixSpringCouple, LaunchClampsCoincidentDistance) {
    f.span(kAtom_x)[1] = 0;
    spring.launch({ctx, f, 0, 0});
    EXPECT_DOUBLE_EQ(spring.last_energy(), (1 - 1e-10) * (1 - 1e-10));
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_EQ(spring.signed_magnitude(), 0);
}
TEST_F(FixSpringCouple, LaunchRespectsEnergyOnly) {
    spring.launch({ctx, f, 0, 0, false});
    EXPECT_EQ(spring.last_energy(), 4);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}
TEST_F(FixSpringCouple, LaunchRejectsInvalidSelection) {
    auto mask = f.span(cpu::kAtomGroupMask);
    for (int bad : {0, -1}) {
        mask[1] = bad;
        EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::invalid_argument);
    }
    mask[1] = 2;
    f.span(kAtom_mass)[1] = 0;
    EXPECT_THROW(spring.launch({ctx, f, 0, 0}), std::invalid_argument);
}
