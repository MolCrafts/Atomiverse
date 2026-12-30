/// @file Closed-form checks of the frozen one-center Hartree energy.
#include "atomiverse/cpu/gpw/gapw_augmentation.h"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/units/frame.h"

namespace
{
using namespace ATV;
using cpu::gpw::GapwAugmentation;
using cpu::gpw::GapwKind;
constexpr double pi = std::numbers::pi;

void set_projection(cpu::Frame& frame, int n)
{
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_tag)[0] = 42;
    using G = GapwAugmentation;
    auto& block = frame.blocks.emplace("gapw", cpu::Block(n * (n + 1) / 2)).first->second;
    const auto insert = [&](auto key) { block.insert(key.key, {.dtype = key.dtype}); };
    insert(G::tag);
    insert(G::row);
    insert(G::column);
    insert(G::hard);
    insert(G::soft);
    int k = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j, ++k)
        {
            frame.span(G::tag)[k] = 42;
            frame.span(G::row)[k] = i;
            frame.span(G::column)[k] = j;
            frame.span(G::hard)[k] = 0;
            frame.span(G::soft)[k] = 0;
        }
    }
}
} // namespace

TEST(GapwAugmentation, CalcEnergyCountsOffDiagonalTwice)
{
    // A unit spherical Gaussian (a/pi)^1.5 exp(-a r^2) has self energy sqrt(a/(2 pi)).
    // Two distinct s primitives multiply to a=1 and Y00^2=1/(4 pi).
    cpu::Frame frame(1);
    set_projection(frame, 2);
    frame.span(GapwAugmentation::hard)[1] = 2 / std::sqrt(pi);
    units::annotate(frame, "electron");
    GapwAugmentation method({{1, {{0, 0.25}, {0, 0.75}}, 0, 1, 4, 0}});
    const double expected = -1 / std::sqrt(2 * pi);
    EXPECT_NEAR(method.calc_energy(frame), expected, 1e-10);
    EXPECT_NEAR(frame.meta.get(kEnergy), expected, 1e-10);
    ASSERT_EQ(method.centers().size(), 1u);
    const auto& center = method.centers().front();
    EXPECT_NEAR(center.hard, 1, 1e-10);
    EXPECT_DOUBLE_EQ(center.soft, 0);
    EXPECT_NEAR(center.monopole, 1, 1e-13);
    EXPECT_NEAR(center.e_h, 1 / std::sqrt(2 * pi), 1e-10);
    EXPECT_NEAR(center.e_0, 2 / std::sqrt(2 * pi), 1e-10);
}

TEST(GapwAugmentation, CalcEnergyCancelsEqualCompleteDensities)
{
    cpu::Frame frame(1);
    set_projection(frame, 1);
    frame.span(GapwAugmentation::hard)[0] = 2;
    frame.span(GapwAugmentation::soft)[0] = 2;
    frame.meta.get(kEnergy) = 17;
    for (double charge : {0., 1.})
    {
        GapwAugmentation method({{1, {{0, 1.}}, charge, 2., 2., 0}});
        EXPECT_NEAR(method.calc_energy(std::as_const(frame)), 0., 1e-14);
        EXPECT_DOUBLE_EQ(method.centers().front().monopole, 0.);
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.);
    }
}

TEST(GapwAugmentation, CalcEnergyPreservesResultsWhenLJReferenceIsMissing)
{
    cpu::Frame frame(1);
    set_projection(frame, 1);
    units::annotate(frame, "electron");
    // A normalized s density exp(-r^2)/pi^(3/2) has unit monopole.
    frame.span(GapwAugmentation::hard)[0] = 4 / std::sqrt(pi);
    GapwAugmentation method({{1, {{0, 0.5}}, 0, 1, 4, 0}});
    const double energy = method.calc_energy(frame);
    ASSERT_NEAR(energy, -1 / std::sqrt(2 * pi), 1e-10);

    frame.span(GapwAugmentation::hard)[0] = 0;
    units::annotate(frame, "lj");
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), energy);
    ASSERT_EQ(method.centers().size(), 1u);
    EXPECT_NEAR(method.centers().front().monopole, 1., 1e-13);
}

TEST(GapwAugmentation, CalcEnergyRetainsCoreWidthDifference)
{
    // Equal (zero) electronic densities leave the two Gaussian self energies.
    cpu::Frame frame(1);
    set_projection(frame, 1);
    GapwAugmentation method({{1, {{0, 1}}, 1, 4, 1, 0}});
    EXPECT_NEAR(method.calc_energy(frame), 1 / std::sqrt(2 * pi), 1e-10);
}

TEST(GapwAugmentation, CalcEnergyCompensatesDipoleOnlyWithinCutoff)
{
    // Only the s-pz cross term survives: rho=z exp(-r^2). Its Coulomb
    // energy is -1/8 times the second z derivative at zero separation
    // of pi^3 erf(R/sqrt(2))/R, hence pi^(5/2) sqrt(2)/24.
    cpu::Frame frame(1);
    set_projection(frame, 4);
    frame.span(GapwAugmentation::hard)[1] = 2 * pi / std::numbers::sqrt3;
    GapwAugmentation monopole({{1, {{0, 0.5}, {1, 0.5}}, 0, 1, 1, 0}});
    GapwAugmentation dipole({{1, {{0, 0.5}, {1, 0.5}}, 0, 1, 1, 1}});
    EXPECT_NEAR(monopole.calc_energy(frame), std::pow(pi, 2.5) * std::sqrt(2.) / 24, 1e-10);
    EXPECT_NEAR(dipole.calc_energy(frame), 0., 1e-13);
    EXPECT_DOUBLE_EQ(dipole.centers().front().monopole, 0.);
}

TEST(GapwAugmentation, ConstructorRejectsInvalidBasis)
{
    const GapwKind kind{1, {{0, 1}}, 0, 1, 1, 0};
    EXPECT_THROW((GapwAugmentation({kind, kind})), std::invalid_argument);
    EXPECT_THROW((GapwAugmentation({kind}, 0)), std::invalid_argument);
    EXPECT_THROW((GapwAugmentation({{1, {{0, -1}}, 0, 1, 1, 0}})), std::invalid_argument);
    EXPECT_THROW((GapwAugmentation({{1, {{0, 1}}, 0, 1, 1, 1}})), std::invalid_argument);
}

TEST(GapwAugmentation, CalcEnergyRejectsMalformedProjection)
{
    cpu::Frame frame(1);
    GapwAugmentation method({{1, {{0, 1}, {0, 2}}, 0, 1, 1, 0}});
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    set_projection(frame, 2);
    frame.span(GapwAugmentation::tag)[0] = 7;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    frame.span(GapwAugmentation::tag)[0] = 42;
    frame.span(GapwAugmentation::row)[1] = 0;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    frame.span(GapwAugmentation::row)[1] = 1;
    frame.span(GapwAugmentation::soft)[1] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
}
