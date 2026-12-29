#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "../../support/model_surfaces.h"
#include "atomiverse/cpu/path/growing_string.h"

using namespace ATV;
using cpu::path::GrowingString;

TEST(GrowingString, ConstructorRejectsInvalidControls)
{
    EXPECT_THROW(GrowingString(0.), std::invalid_argument);
    EXPECT_THROW(GrowingString(-1.), std::invalid_argument);
    EXPECT_THROW(GrowingString{INFINITY}, std::invalid_argument);
    EXPECT_THROW(GrowingString{NAN}, std::invalid_argument);
    EXPECT_THROW(GrowingString(1., 0.), std::invalid_argument);
    EXPECT_THROW(GrowingString(1., 1., 0), std::invalid_argument);
    EXPECT_THROW(GrowingString(1., 1., 1, -1.), std::invalid_argument);
}

TEST(GrowingString, RunBoundsBothTipsAndEvaluatesTheRelaxedCoordinates)
{
    cpu::Frame start(1);
    start.box = cpu::Box::cubic(20.0);
    start.span(kAtom_tag)[0] = 1;
    start.span(kAtom_type)[0] = 1;
    start.span(kAtom_mass)[0] = 1;
    start.span(kAtom_x)[0] = -1;
    start.span(kAtom_y)[0] = 1;
    start.span(kAtom_z)[0] = 0;
    auto end = start;
    end.span(kAtom_x)[0] = 1;
    GrowingString band(.25, 1., 1);
    band.set_units("metal");
    band.set_evaluator(atv_test::double_well_surface());
    EXPECT_EQ(band.run(start, end), 1);
    EXPECT_FALSE(band.joined());
    EXPECT_FALSE(band.converged());
    ASSERT_EQ(band.n_images(), 4);
    // V=(x²-1)²+y²/2. At x=±3/4 the normal force is -1 along y,
    // so clipping the step at h/2 gives y=7/8 and V=147/256.
    for (int i : {1, 2})
    {
        cpu::Frame tip;
        band.image(i, tip);
        EXPECT_DOUBLE_EQ(tip.span(kAtom_x)[0], i == 1 ? -.75 : .75);
        EXPECT_DOUBLE_EQ(tip.span(kAtom_y)[0], .875);
        EXPECT_DOUBLE_EQ(tip.span(kAtom_fy)[0], -.875);
        EXPECT_DOUBLE_EQ(band.energy(i), 147. / 256);
    }
    EXPECT_THROW(band.projected_force(1), std::runtime_error);
}

TEST(GrowingString, RunRejectsDegenerateAndUnrepresentableBands)
{
    cpu::Frame start(1);
    start.span(kAtom_x)[0] = 0;
    start.span(kAtom_y)[0] = 0;
    start.span(kAtom_z)[0] = 0;
    auto end = start;
    GrowingString band(1.);
    EXPECT_THROW(band.run(start, end), std::invalid_argument);
    end.span(kAtom_x)[0] = 1e20;
    EXPECT_THROW(band.run(start, end), std::invalid_argument);
    end.span(kAtom_x)[0] = NAN;
    EXPECT_THROW(band.run(start, end), std::invalid_argument);
    EXPECT_EQ(band.n_images(), 0);
    EXPECT_THROW(band.energy(0), std::runtime_error);
    EXPECT_THROW(band.max_energy(), std::runtime_error);
    EXPECT_THROW(band.image(0, end), std::runtime_error);
}
