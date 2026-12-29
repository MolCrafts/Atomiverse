#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/potentials/aspherical_ion.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"

namespace
{
using namespace ATV;

constexpr cpu::DipolarShape oxygen{0.5287, 1.5723, 1.6838};
constexpr cpu::IonRadial oxygen_pair{970.7, 2.674, 68.2, 783, 1, 1};
constexpr cpu::IonLigand silicon{37.15, 1.499, 47863, 9.921, {2930.9, 3.906, 2, 25, 2.2, 2.2}};

TEST(AsphericalIon, ConstructorRejectsInvalidParameters)
{
    using Ion = cpu::AsphericalIon;
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(Ion(0, 0, oxygen, oxygen_pair, {{1, silicon}}), std::invalid_argument);
    EXPECT_THROW(Ion(4, 0, {0, 1, 1}, oxygen_pair, {{1, silicon}}), std::invalid_argument);
    EXPECT_THROW(Ion(4, 0, oxygen, oxygen_pair, {{0, silicon}}), std::invalid_argument);
    EXPECT_THROW(Ion(4, 0, oxygen, oxygen_pair, {{1, silicon}}, inf), std::invalid_argument);
    EXPECT_THROW(Ion(4, 0, oxygen, oxygen_pair, {{1, silicon}}, 1e-13, 0), std::invalid_argument);
    auto bad = silicon;
    bad.radial.m6 = inf;
    EXPECT_THROW(Ion(4, 0, oxygen, oxygen_pair, {{1, bad}}), std::invalid_argument);
}

TEST(AsphericalIon, ConstructorRejectsInvalidQuadrupolarExponent)
{
    for (double eta : {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(cpu::AsphericalIon(4, 0, oxygen, oxygen_pair, {{1, silicon}}, 1e-13, 50, eta),
                     std::invalid_argument);
    }
}

void check_cutoff(std::optional<double> eta)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(24);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i;
        frame.span(kAtom_x)[i] = 2 + 4 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 2;
    }
    frame.meta.get(kEnergy) = 3;
    frame.meta.get(kEnergyPair) = 1;
    test::ListedFrame listed(frame, 4);
    listed.context.units = units::from_style("electron");
    cpu::AsphericalIon ion(4, 0, oxygen, oxygen_pair, {{1, silicon}}, 1e-13, 50, eta);
    ion.build({listed.context, frame});
    ion.launch({listed.context, frame, 0, 0, false, false});
    // At r = cutoff the minimum is exactly s = ν = 0, leaving 2D (Serva et al., Eq. 10).
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 3 + 2 * oxygen.D);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), 1 + 2 * oxygen.D);
    EXPECT_DOUBLE_EQ(ion.radius_changes()[0], 0);
    ASSERT_EQ(ion.shape_tensors().size(), 12U);
    for (double component : ion.shape_tensors())
        EXPECT_DOUBLE_EQ(component, 0);
}

TEST(AsphericalIon, LaunchExcludesBoundaryAndAddsAbsoluteSelfEnergy) { check_cutoff(std::nullopt); }

TEST(AsphericalIon, LaunchLeavesQuadrupoleZeroAtCutoff) { check_cutoff(2.0); }
} // namespace
