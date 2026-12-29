#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_umbrella.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace ATV;

namespace
{

struct ImproperUmbrella : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::ImproperUmbrella pot{{2}, {0}};
    void SetUp() override
    {
        frame.box = cpu::Box::cubic(40);
        frame.span(kAtom_x)[1] = 1;
        frame.span(kAtom_y)[2] = 1;
        frame.span(kAtom_x)[3] = 3;
        frame.span(kAtom_z)[3] = 4;
        frame.rebuild_tag_index(0, 4);
        frame.add_improper(0, 1, 2, 3, 0);
        pot.build({ctx, frame});
    }
    void TearDown() override { pot.destroy({ctx, frame}); }
};
TEST_F(ImproperUmbrella, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::ImproperUmbrella({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({1}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({1}, {std::numbers::pi}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({std::numeric_limits<double>::max()}, {0.5}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({NAN}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperUmbrella({1}, {INFINITY}), std::invalid_argument);
}
TEST_F(ImproperUmbrella, LaunchRejectsMissingType)
{
    frame.span(kAtom_improper_type)(1, 0) = 1;
    EXPECT_THROW(pot.launch({ctx, frame, 0, 0}), std::runtime_error);
}
TEST_F(ImproperUmbrella, LaunchUsesSignedProjectionForIndependentRequests)
{
    // IL = (3,0,4) gives s = -3/5 and E = 2(1+3/5).
    // dE/dx = 2 z² / |IL|³, dE/dz = -2 x z / |IL|³.
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            frame.meta.get(kEnergy) = 1;
            frame.meta.get(kEnergyImproper) = 2;
            frame.meta.get(kStress).fill(0);
            frame.span(kAtom_fx)[3] = frame.span(kAtom_fz)[3] = 0;
            pot.launch({ctx, frame, 0, 0, force, stress});
            EXPECT_NEAR(frame.meta.get(kEnergy), 4.2, 1e-12);
            EXPECT_NEAR(frame.meta.get(kEnergyImproper), 5.2, 1e-12);
            EXPECT_NEAR(frame.span(kAtom_fx)[3], force ? -0.256 : 0, force ? 1e-12 : 0);
            EXPECT_NEAR(frame.span(kAtom_fz)[3], force ? 0.192 : 0, force ? 1e-12 : 0);
            EXPECT_NEAR(frame.meta.get(kStress)[0], stress ? -0.768 : 0, stress ? 1e-12 : 0);
        }
    }
}

TEST_F(ImproperUmbrella, LaunchUsesRegularizedForceAtTiltFloor)
{
    // IL = (x,0,1), c = 1/sqrt(1+x²), s = -0.001. The force law keeps
    // ds/dc = -c/s, so Fx = 2 (-c/s) dc/dx even on the energy plateau.
    constexpr double x = 0.0005;
    constexpr double fx = -2000 * x / ((1 + x * x) * (1 + x * x));
    frame.span(kAtom_x)[3] = x;
    frame.span(kAtom_z)[3] = 1;
    pot.launch({ctx, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergyImproper), 2.002, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[3], fx, 1e-12);
    EXPECT_NEAR(frame.meta.get(kStress)[0], x * fx, 1e-12);
}

TEST_F(ImproperUmbrella, LaunchRefreshesPartnersAndRetriesAnIncompleteTopology)
{
    pot.launch({ctx, frame});
    frame.span(kAtom_improper_atom)(1, 2) = 99;
    frame.notify_topology_changed();
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    // Exchange K and L. IL now points along y and lies in the new plane's normal direction.
    frame.span(kAtom_improper_atom)(1, 1) = 3;
    frame.span(kAtom_improper_atom)(1, 2) = 2;
    frame.notify_topology_changed();
    frame.meta.get(kEnergyImproper) = 0;
    pot.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergyImproper), 2 * (1 - 0.001), 1e-12);
}

TEST_F(ImproperUmbrella, LaunchImagesPartnersAboutJ)
{
    // Relative to J at x=12 the L image has x=21. Wrapping about I would give -19.
    frame.span(kAtom_x)[1] = 12;
    frame.span(kAtom_x)[3] = 21;
    frame.span(kAtom_z)[3] = 16;
    pot.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergyImproper), 2 * (1 + 21 / std::hypot(21., 16.)), 1e-12);
}

TEST_F(ImproperUmbrella, LaunchRejectsUndefinedDirections)
{
    frame.span(kAtom_x)[1] = 0;
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_y)[2] = 0;
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
}
} // namespace
