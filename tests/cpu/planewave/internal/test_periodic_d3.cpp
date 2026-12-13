#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include <gtest/gtest.h>

using namespace ATV;
using namespace ATV::cpu::pw::internal;
namespace d3 = ATV::pw::internal::d3;

TEST(PeriodicD3, InterpolateDifferentiatesBothCentersAndHandlesUnderflow) {
    constexpr double step = 1e-5;
    const auto result = d3::interpolate(8, 1, 1.2, 0.6);
    auto value = [](double left, double right) {
        return d3::interpolate(8, 1, left, right).value;
    };
    EXPECT_NEAR(result.first,
                (value(1.2 + step, 0.6) - value(1.2 - step, 0.6)) / (2 * step),
                1e-8);
    EXPECT_NEAR(result.second,
                (value(1.2, 0.6 + step) - value(1.2, 0.6 - step)) / (2 * step),
                1e-8);
    EXPECT_DOUBLE_EQ(value(100, 100), 5.3717);
}

TEST(PeriodicD3, PairDifferentiatesBothDampingLaws) {
    for (auto damping : {D3Damping::zero, D3Damping::bj}) {
        auto term = [=](double squared) {
            return d3::pair(damping, squared, 4.5, 15);
        };
        EXPECT_NEAR(term(30).derivative[0],
                    (term(30.001).energy - term(29.999).energy) / .002, 1e-13);
    }
}

TEST(PeriodicD3, TriangleDifferentiatesAllTranslatedEdges) {
    std::array<double, 3> sides{30, 35, 40};
    auto term = [&] {
        return d3::triangle(sides[0], sides[1], sides[2], 90);
    };
    const auto result = term();
    for (int axis = 0; axis < 3; ++axis) {
        sides[axis] += .001;
        const double upper = term().energy;
        sides[axis] -= .002;
        const double lower = term().energy;
        sides[axis] += .001;
        EXPECT_NEAR(result.derivative[axis], (upper - lower) / .002, 1e-16);
    }
}

TEST(PeriodicD3, ConstructorPreservesSelfImageVirialAndTranslationSymmetry) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 8;
    auto evaluate = [&](double length, bool atm) {
        frame.box = cpu::Box::cubic(length);
        return PeriodicD3(frame, D3Damping::bj, atm);
    };
    const auto full = evaluate(5, true);
    const auto pair = evaluate(5, false);
    const double trace = 3 * (full.virial_ha[0] - pair.virial_ha[0]);
    EXPECT_GT(std::abs(trace), 1e-9);
    auto atm = [&](double length) {
        return evaluate(length, true).energy_ha
               - evaluate(length, false).energy_ha;
    };
    EXPECT_NEAR(trace, -(atm(5.00005) - atm(4.99995)) / 2e-5, 1e-11);
    EXPECT_EQ(full.forces_ha_bohr[0], (std::array<double, 3>{}));
    frame.span(kAtom_x)[0] += 5;
    EXPECT_DOUBLE_EQ(evaluate(5, true).energy_ha, full.energy_ha);
}

TEST(PeriodicD3, ConstructorRejectsUnknownSpecies) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(5);
    frame.span(kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(PeriodicD3(frame, D3Damping::bj, true), std::invalid_argument);
}
