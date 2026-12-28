/// @file tests/cpu/path/test_irc.cpp
/// @brief Unit tests of `cpu::path::Irc` (cpu/path/irc.h).
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/path/irc.h"
#include "atomiverse/cpu/vibration/hessian_result.h"

#include "../../support/model_surfaces.h"

namespace {
using namespace ATV;
using atv_test::FrameFunction;
using cpu::path::Irc;

/// V = (-x0^2 + 8 x1^2)/2 for two atoms of mass 1 and 16.
FrameFunction coupled_masses() {
    return FrameFunction{[](cpu::Frame& f) {
        const auto x = f.span(kAtom_x);
        f.meta.get(kEnergy) = .5 * (-x[0] * x[0] + 8 * x[1] * x[1]);
        f.span(kAtom_fx)[0] = x[0];
        f.span(kAtom_fx)[1] = -8 * x[1];
    }};
}

cpu::Frame two_masses() {
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_mass)[1] = 16;
    return f;
}

cpu::Frame particle(double x = 0, double y = 0) {
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = x;
    f.span(kAtom_y)[0] = y;
    return f;
}

constexpr std::array along_x{1., 0., 0.};

/// Downhill in |x|, uphill in y.
FrameFunction ridge() {
    return FrameFunction{[](cpu::Frame& f) {
        const double x = f.span(kAtom_x)[0];
        f.meta.get(kEnergy) = -std::abs(x);
        f.span(kAtom_fx)[0] = x < 0 ? -1 : 1;
    }};
}

/// Largest deviation of the forward path from the exact steepest descent.
double path_error(double step, int steps) {
    Irc irc(step, steps, 1e-3, .5);
    irc.set_evaluator(coupled_masses());
    const std::array mode{1., 0., 0., .9, 0., 0.};
    irc.run(two_masses(), mode);
    cpu::Frame f;
    irc.forward_image(0, f);
    const double a = f.span(kAtom_x)[0], b = f.span(kAtom_x)[1];
    double worst = 0;
    for (int i = 1; i <= steps; ++i) {
        irc.forward_image(i, f);
        // In time, x0 grows with rate 1/1 and x1 decays with rate 8/16.
        const double exact = b / std::sqrt(f.span(kAtom_x)[0] / a);
        worst = std::max(worst, std::abs(f.span(kAtom_x)[1] - exact));
    }
    return worst;
}
} // namespace

TEST(Irc, RunFollowsMassWeightedDescentOfAllAtomsToSecondOrder) {
    const double coarse = path_error(.05, 40), fine = path_error(.025, 80);
    // x1 falls from 0.084 to about 0.035 on this path.
    EXPECT_LT(coarse, 1e-4);
    EXPECT_GT(coarse / fine, 3);
}

TEST(Irc, RunReachesBothMinimaOfMullerBrownSurface) {
    // Newton iterations on the analytic gradient gave the saddle, its unstable
    // direction and the two minima.
    Irc irc(.05, 500, 1e-2, .05);
    irc.set_evaluator(atv_test::muller_brown_surface());
    irc.run(particle(-0.8220015587, 0.6243128028),
            std::array{-0.76139636, 0.64828666, 0.});
    ASSERT_TRUE(irc.forward_converged());
    ASSERT_TRUE(irc.backward_converged());
    cpu::Frame f;
    irc.forward_image(irc.forward_updates(), f);
    EXPECT_NEAR(f.span(kAtom_x)[0], -0.55822363, 1e-4);
    EXPECT_NEAR(f.span(kAtom_y)[0], 1.44172584, 1e-4);
    irc.backward_image(irc.backward_updates(), f);
    EXPECT_NEAR(f.span(kAtom_x)[0], -0.05001082, 1e-4);
    EXPECT_NEAR(f.span(kAtom_y)[0], 0.4666941, 1e-4);
    double last = irc.saddle_energy();
    for (double e : irc.forward_energies()) {
        EXPECT_LT(e, last);
        last = e;
    }
}

TEST(Irc, ForwardCoordinatesMeasurePathLengthFromSaddle) {
    Irc irc(.25, 2, 1e-3, .5);
    irc.set_evaluator(ridge());
    irc.run(particle(), along_x);
    EXPECT_EQ(irc.forward_coordinates(), (std::vector<double>{.5, .75, 1}));
    EXPECT_EQ(irc.forward_energies(), (std::vector<double>{-.5, -.75, -1}));
    EXPECT_EQ(irc.backward_energies(), irc.forward_energies());
    EXPECT_EQ(irc.saddle_energy(), 0);
    EXPECT_FALSE(irc.forward_converged());
    cpu::Frame out;
    irc.backward_image(2, out);
    EXPECT_EQ(out.span(kAtom_x)[0], -1);
    EXPECT_EQ(out.span(kAtom_fx)[0], -1);
    EXPECT_EQ(out.meta.get(kEnergy), -1);
    EXPECT_THROW(irc.forward_image(-1, out), std::out_of_range);
    EXPECT_THROW(irc.backward_image(3, out), std::out_of_range);
}

TEST(Irc, RunTakesImaginaryModeOfHessianResult) {
    Irc given(.05, 5, 1e-3, .5), found(.05, 5, 1e-3, .5);
    given.set_evaluator(coupled_masses());
    found.set_evaluator(coupled_masses());
    given.run(two_masses(), std::array{1., 0., 0., 0., 0., 0.});
    cpu::vib::HessianResult h;
    h.normal_modes = xt::zeros<double>({6, 2});
    h.normal_modes(0, 0) = 1;
    h.normal_modes(3, 1) = 1;
    h.n_imaginary = 1;
    found.run(two_masses(), h);
    EXPECT_EQ(found.forward_energies(), given.forward_energies());
    for (int wrong : {0, 2}) {
        h.n_imaginary = wrong;
        EXPECT_THROW(found.run(two_masses(), h), std::invalid_argument);
    }
}

TEST(Irc, RunKeepsFixedAtomsInPlace) {
    auto saddle = two_masses();
    saddle.span(kAtom_x)[1] = .3;
    saddle.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                           kColNone, kDynamicFieldId});
    saddle.span(minimizer::kAtomFixed)[1] = 1;
    Irc irc(.1, 3);
    irc.set_evaluator(coupled_masses());
    irc.run(saddle, std::array{1., 0., 0., 0., 0., 0.});
    cpu::Frame f;
    irc.forward_image(3, f);
    EXPECT_EQ(f.span(kAtom_x)[1], .3);
    EXPECT_NEAR(f.span(kAtom_x)[0], .35, 1e-14);
    EXPECT_NEAR(irc.forward_final_max_force(), .35, 1e-14);
    EXPECT_THROW(irc.run(saddle, std::array{1., 0., 0., 1., 0., 0.}),
                 std::invalid_argument);
}

TEST(Irc, RunShortensStepPastMinimumWithoutRecordingIt) {
    // A well of depth 1/2 at |x| = 1 and a cusp at the saddle.
    Irc irc(1, 40, 1e-6, .375);
    irc.set_evaluator(FrameFunction{[](cpu::Frame& f) {
        const double x = f.span(kAtom_x)[0], d = std::abs(x) - 1;
        f.meta.get(kEnergy) = .5 * d * d;
        f.span(kAtom_fx)[0] = x < 0 ? d : -d;
    }});
    irc.run(particle(), along_x);
    EXPECT_TRUE(irc.forward_converged());
    EXPECT_TRUE(irc.backward_converged());
    const auto& energies = irc.forward_energies();
    for (size_t i = 1; i < energies.size(); ++i)
        EXPECT_LT(energies[i], energies[i - 1]);
}

TEST(Irc, ConstructorRejectsInvalidControls) {
    for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(Irc{bad}, std::invalid_argument);
        EXPECT_THROW(Irc(.1, 2, bad), std::invalid_argument);
        EXPECT_THROW(Irc(.1, 2, .1, bad), std::invalid_argument);
    }
    EXPECT_THROW(Irc(.1, 0), std::invalid_argument);
}

TEST(Irc, RunRejectsInvalidSaddleModeMassAndEvaluator) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Irc irc;
    EXPECT_THROW(irc.run(particle(), along_x), std::runtime_error);
    irc.set_evaluator(ridge());
    EXPECT_THROW(irc.run(cpu::Frame{}, along_x), std::invalid_argument);
    EXPECT_THROW(irc.run(particle(nan), along_x), std::domain_error);
    EXPECT_THROW(irc.run(particle(), std::array{0., 0., 0.}),
                 std::invalid_argument);
    EXPECT_THROW(irc.run(particle(), std::array{nan, 1., 0.}),
                 std::invalid_argument);
    EXPECT_THROW(irc.run(particle(), std::array{1., 0.}),
                 std::invalid_argument);
    auto massless = particle();
    massless.span(kAtom_mass)[0] = 0;
    EXPECT_THROW(irc.run(massless, along_x), std::invalid_argument);
    EXPECT_THROW(irc.forward_energies(), std::runtime_error);
}

TEST(Irc, RunRejectsModeThatClimbs) {
    Irc irc;
    irc.set_evaluator(coupled_masses());
    EXPECT_THROW(irc.run(two_masses(), std::array{0., 0., 0., 1., 0., 0.}),
                 std::invalid_argument);
}

TEST(Irc, RunRetainsBothHistoriesAfterSecondBranchFails) {
    bool fail = false;
    Irc irc(.1, 2);
    irc.set_evaluator(FrameFunction{[&](cpu::Frame& f) {
        const double x = f.span(kAtom_x)[0];
        if (fail && x < 0)
            throw std::runtime_error("second branch");
        f.meta.get(kEnergy) = -x * x;
        f.span(kAtom_fx)[0] = 2 * x;
    }});
    irc.run(particle(), along_x);
    const auto forward = irc.forward_energies(),
               backward = irc.backward_energies();
    fail = true;
    EXPECT_THROW(irc.run(particle(), along_x), std::runtime_error);
    EXPECT_EQ(irc.forward_energies(), forward);
    EXPECT_EQ(irc.backward_energies(), backward);
}
