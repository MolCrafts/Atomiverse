#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/pair_zbl.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include <gtest/gtest.h>
namespace {
using namespace ATV;
using cpu::PairZBL;
TEST(PairZBL, ConstructorRejectsInvalidRadii) {
    EXPECT_THROW(PairZBL(0, 3), std::invalid_argument);
    EXPECT_THROW(PairZBL(3, 3), std::invalid_argument);
    EXPECT_THROW(PairZBL(1, INFINITY), std::invalid_argument);
}
TEST(PairZBL, BuildRequiresPhysicalScale) {
    cpu::Frame f(2);
    cpu::Context ctx;
    PairZBL pair(1, 3);
    EXPECT_THROW(pair.build({ctx, f}), std::invalid_argument);
}
struct PairZBLTest : testing::Test {
    cpu::Context ctx;
    cpu::Frame f{2};
    PairZBL pair{1, 3};
    cpu::md::PairList list = atv_test::potentials::all_pairs_half(2);
    void SetUp() override {
        ctx.units = units::from_style("metal");
        ctx.md.pair_list = &list;
        f.box = cpu::Box::cubic(12);
        pair.build({ctx, f});
    }
    std::pair<double, double> sample(double r, int a = 8, int b = 14) {
        f.span(kAtom_atomic_number)[0] = a;
        f.span(kAtom_atomic_number)[1] = b;
        f.span(kAtom_x)[1] = r;
        f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
        f.meta.set(kEnergy, 0.);
        pair.launch({ctx, f, 0, 0});
        return {f.meta.get(kEnergy), f.span(kAtom_fx)[0]};
    }
};
TEST_F(PairZBLTest, LaunchRejectsInvalidNuclei) {
    EXPECT_THROW(sample(1, 0), std::invalid_argument);
    EXPECT_THROW(sample(1, 119), std::invalid_argument);
    EXPECT_THROW(sample(0), std::runtime_error);
}
TEST_F(PairZBLTest, LaunchMatchesEnergyDerivativeAcrossSwitch) {
    constexpr double h = 1e-5;
    for (double r : {0.9, 1., 1.5, 2.5, 3.}) {
        auto [energy, force] = sample(r);
        EXPECT_EQ(sample(r, 14, 8), std::make_pair(energy, force));
        double left = sample(r - h).first;
        double right = sample(r + h).first;
        EXPECT_NEAR(force, (right - left) / (2 * h),
                    1e-8 * (1 + std::abs(force)));
    }
    EXPECT_EQ(sample(3), std::make_pair(0., 0.));
}
} // namespace
