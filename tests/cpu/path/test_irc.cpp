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

TEST(Irc, RunHalvesReversedTrialWithoutRecordingIt) {
    cpu::Frame saddle(1), out;
    cpu::path::Irc irc(1, 1, 1e-8, .375);
    irc.set_force_fn([](cpu::Frame& f) {
        const double y = f.span(kAtom_y)[0];
        f.meta.get(kEnergy) = .5 * y * y;
        f.span(kAtom_fy)[0] = -y;
        f.span(kAtom_fx)[0] = f.span(kAtom_fz)[0] = 0;
    });
    irc.run(saddle);
    EXPECT_EQ(irc.forward_updates(), 1);
    irc.forward_image(1, out);
    EXPECT_EQ(out.span(kAtom_y)[0], .125);
    EXPECT_EQ(irc.forward_final_force_norm(), .125);
    EXPECT_EQ(irc.backward_final_force_norm(), .125);
    EXPECT_FALSE(irc.forward_converged());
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
