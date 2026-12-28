/// @file tests/cpu/path/test_irc.cpp
/// @brief Unit tests of `cpu::path::Irc` (cpu/path/irc.h) on the analytic
///        Mueller-Brown surface.
#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/irc.h"

using namespace ATV;

TEST(Irc, RunDescendsFromSaddleIntoBothWells) {
    cpu::Frame saddle(1);
    // Near published MB saddle (−0.822, 0.624)
    saddle.span(kAtom_x)[0] = -0.822;
    saddle.span(kAtom_y)[0] = 0.624;
    saddle.span(kAtom_z)[0] = 0;
    saddle.span(kAtom_mass)[0] = 1.0;
    saddle.span(kAtom_type)[0] = 1;
    saddle.span(kAtom_tag)[0] = 1;
    saddle.box = cpu::Box::cubic(100.0);

    cpu::path::Irc irc(0.02, 200, 1e-2, 0.1);
    irc.use_muller_brown();
    irc.run(saddle, 0.0, 1.0);

    auto check_mono = [](const std::vector<double>& E) {
        for (std::size_t i = 1; i < E.size(); ++i) {
            // Allow small numerical rises of 1.0 energy unit on MB surface.
            EXPECT_LE(E[i], E[i - 1] + 1.0) << "i=" << i;
        }
    };
    check_mono(irc.forward_energies());
    check_mono(irc.backward_energies());
    // Both ends should be deep in a well (MB minima ~ −146 and −81)
    EXPECT_LT(irc.forward_final_energy(), -50.0);
    EXPECT_LT(irc.backward_final_energy(), -50.0);
}

TEST(Irc, ConstructorRejectsInvalidControls) {
    using cpu::path::Irc;
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(Irc{bad}, std::invalid_argument);
        EXPECT_THROW(Irc(.1, 2, bad), std::invalid_argument);
        EXPECT_THROW(Irc(.1, 2, .1, bad), std::invalid_argument);
    }
    EXPECT_THROW(Irc(.1, 0), std::invalid_argument);
    EXPECT_THROW(Irc(.1, std::numeric_limits<int>::max()),
                 std::invalid_argument);
}

TEST(Irc, RunRejectsInvalidSaddleModeAndEvaluator) {
    cpu::Frame f(1);
    cpu::path::Irc irc;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(irc.run(f), std::runtime_error);
    irc.use_muller_brown();
    EXPECT_THROW(irc.run(cpu::Frame{}), std::invalid_argument);
    EXPECT_THROW(irc.run(cpu::Frame{2}), std::invalid_argument);
    EXPECT_THROW(irc.run(f, 0, 0), std::invalid_argument);
    EXPECT_THROW(irc.run(f, nan, 1), std::invalid_argument);
    f.span(kAtom_x)[0] = nan;
    EXPECT_THROW(irc.run(f), std::invalid_argument);
    f.span(kAtom_x)[0] = 0;
    irc.set_force_fn([](cpu::Frame& image) { image.meta.get(kEnergy) = 0; });
    EXPECT_THROW(irc.run(f), std::invalid_argument);
    irc.set_force_fn([](cpu::Frame& image) {
        image.meta.get(kEnergy) = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            image.span(key)[0] = std::numeric_limits<double>::max();
    });
    EXPECT_THROW(irc.run(f), std::invalid_argument);
    EXPECT_THROW(irc.forward_energies(), std::runtime_error);
}

TEST(Irc, RunMovesAtEqualityAndStopsAtZeroIndependently) {
    cpu::Frame saddle(1), out;
    cpu::path::Irc irc(.25, 2, 1, .5);
    irc.set_force_fn([](cpu::Frame& f) {
        f.meta.get(kEnergy) = -f.span(kAtom_x)[0];
        f.span(kAtom_fx)[0] = f.span(kAtom_y)[0] > 0 ? 1 : 0;
        f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    });
    irc.run(saddle);
    EXPECT_FALSE(irc.forward_converged());
    EXPECT_TRUE(irc.backward_converged());
    EXPECT_EQ(irc.forward_updates(), 2);
    EXPECT_EQ(irc.backward_updates(), 0);
    EXPECT_EQ(irc.forward_energies(), (std::vector<double>{0, -.25, -.5}));
    irc.forward_image(2, out);
    EXPECT_EQ(out.span(kAtom_x)[0], .5);
    EXPECT_EQ(out.span(kAtom_fx)[0], 1);
    EXPECT_EQ(out.meta.get(kEnergy), -.5);
    irc.backward_image(0, out);
    EXPECT_EQ(out.span(kAtom_y)[0], -.5);
    EXPECT_THROW(irc.forward_image(-1, out), std::out_of_range);
    EXPECT_THROW(irc.backward_image(1, out), std::out_of_range);
}

TEST(Irc, RunRetainsBothHistoriesAfterSecondBranchFails) {
    cpu::Frame saddle(1);
    cpu::path::Irc irc(.01, 1);
    irc.use_muller_brown();
    irc.run(saddle);
    auto forward = irc.forward_energies(), backward = irc.backward_energies();
    irc.set_force_fn([](cpu::Frame& f) {
        if (f.span(kAtom_y)[0] < 0)
            throw std::runtime_error("second branch");
        f.meta.get(kEnergy) = 1;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            f.span(key)[0] = 0;
    });
    EXPECT_THROW(irc.run(saddle), std::runtime_error);
    EXPECT_EQ(irc.forward_energies(), forward);
    EXPECT_EQ(irc.backward_energies(), backward);
}
