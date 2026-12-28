#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/pair_zbl.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include <gtest/gtest.h>
namespace {
using namespace ATV;

struct PairZBL : testing::Test {
    cpu::Context ctx;
    cpu::Frame f{2};
    cpu::PairZBL pair{1, 3};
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
TEST_F(PairZBL, ConstructorRejectsInvalidRadii) {
    EXPECT_THROW(cpu::PairZBL(0, 3), std::invalid_argument);
    EXPECT_THROW(cpu::PairZBL(3, 3), std::invalid_argument);
    EXPECT_THROW(cpu::PairZBL(1, INFINITY), std::invalid_argument);
}
TEST_F(PairZBL, BuildRequiresPhysicalScale) {
    ctx.units = units::UnitSystem::lj();
    EXPECT_THROW(pair.build({ctx, f}), std::invalid_argument);
}
TEST_F(PairZBL, LaunchRejectsInvalidNuclei) {
    EXPECT_THROW(sample(1, 0), std::invalid_argument);
    EXPECT_THROW(sample(1, 119), std::invalid_argument);
    EXPECT_THROW(sample(0), std::runtime_error);
    f.block("atoms").erase(kAtom_atomic_number.key);
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), cpu::column_error);
}
TEST_F(PairZBL, LaunchMatchesEnergyDerivativeAcrossSwitch) {
    constexpr double h = 1e-5;
    // Below the switch the slope is the bare screened derivative.
    const double inv = (std::pow(8., 0.23) + std::pow(14., 0.23)) / 0.46850;
    auto derivative = [inv](double d) {
        return (1 + d * inv) * std::exp(-d * inv);
    };
    EXPECT_NEAR(
        sample(1).second,
        -112 * units::coulomb
            * (0.02817 * derivative(0.20162) + 0.28022 * derivative(0.40290)
               + 0.50986 * derivative(0.94229) + 0.18175 * derivative(3.19980)),
        1e-11);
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
TEST_F(PairZBL, LaunchMatchesDirectEvaluationAtIntervalEdges) {
    // The fixture builds before any nuclei are assigned, so this pair
    // initially follows the direct path used for newly arriving species.
    for (int z : {1, 118}) {
        sample(1, z, z);
        cpu::PairZBL cached{1, 3};
        cached.build({ctx, f});
        for (int b = 1; b < 1024; ++b) {
            const double edge = 3 * std::sqrt(b / 1024.);
            for (double r :
                 {std::nextafter(edge, 0.), std::nextafter(edge, 3.)}) {
                const auto [energy, force] = sample(r, z, z);
                f.span(kAtom_fx)[0] = f.span(kAtom_fx)[1] = 0;
                f.meta.set(kEnergy, 0.);
                cached.launch({ctx, f, 0, 0});
                EXPECT_NEAR(f.meta.get(kEnergy), energy,
                            1e-8 * std::abs(energy))
                    << r;
                EXPECT_NEAR(f.span(kAtom_fx)[0], force, 1e-8 * std::abs(force))
                    << r;
            }
        }
    }
}
} // namespace
