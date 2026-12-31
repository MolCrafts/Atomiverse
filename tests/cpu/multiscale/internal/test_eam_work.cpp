/// @file tests/cpu/multiscale/internal/test_eam_work.cpp
#include "atomiverse/cpu/multiscale/internal/eam_work.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

using ATV::cpu::EAMPotential;
using ATV::cpu::multiscale::internal::BondDrift;
using ATV::cpu::multiscale::internal::BondPath;
using ATV::cpu::multiscale::internal::integrate_eam;
using ATV::cpu::multiscale::internal::SiteWork;

namespace
{

// Sutton & Chen, Philos. Mag. Lett. 61, 139 (1990), Cu (n = 9, m = 6).
const EAMPotential copper(molrs::Element::Cu, "sutton-chen");
constexpr double a = 3.61, eps = .012382, c = 39.432, rc = 6.5;

void expect_work(const SiteWork& value, double jump, double raw, double smooth)
{
    EXPECT_NEAR(value.jump, jump, 1e-14);
    EXPECT_NEAR(value.raw, raw, 1e-13);
    EXPECT_NEAR(value.smooth, smooth, 1e-13);
}

} // namespace

TEST(EamWork, IntegrateEamGroupsSimultaneousChangesAgainstTheEntireBackground)
{
    // Three fixed dimers. Arms 0-2 and 0-4 enter at t = 1/2.
    // For n new arms, the closed-form increment relative to a dimer is
    // eps * [n*w*((a/r)^9-(a/rc)^9)/2 - c*(sqrt((a/2.5)^6+n*w*(a/r)^6)-(a/2.5)^3)].
    // Evaluate at (rc,1) for the jump, then (6.375,1) or (6.375,10z^3-15z^4+6z^5), z=5/26.
    std::array bonds{BondDrift{0, 1, {-2.5, 0, 0}, {-2.5, 0, 0}}, BondDrift{0, 2, {6.625, 0, 0}, {6.375, 0, 0}},
                     BondDrift{0, 4, {0, 6.625, 0}, {0, 6.375, 0}}, BondDrift{2, 3, {2.5, 0, 0}, {2.5, 0, 0}},
                     BondDrift{4, 5, {0, 2.5, 0}, {0, 2.5, 0}}};
    for (double sign : {1., -1.})
    {
        const BondPath path(6, bonds, 2, 5.85, rc, 6.8);
        for (int order : {8, 16})
        {
            const auto work = integrate_eam(copper, path, order);
            ASSERT_EQ(work.size(), 6u);
            expect_work(work[0], -sign * .004751162272912232, -sign * .0005741377809164818,
                        -sign * .00027836660784070116);
            for (int i : {2, 4})
            {
                expect_work(work[i], -sign * .0023774974520795393, -sign * .0002875702933390376,
                            -sign * .00013918992144104498);
            }
            for (int i : {1, 3, 5})
                expect_work(work[i], 0, 0, 0);
        }
        for (auto& bond : bonds)
            std::swap(bond.start, bond.end);
    }
}

TEST(EamWork, IntegrateEamRegularizesTheFirstAndLastNeighbor)
{
    // F(f(rc)) = -eps*c*(a/rc)^3. At 6.375 the switched energy is
    // eps * [w*((a/r)^9-(a/rc)^9)/2 - c*sqrt(w)*(a/r)^3], w = 10z^3-15z^4+6z^5, z = 5/26.
    const double jump = -eps * c * std::pow(a / rc, 3);
    const double raw = eps * (.5 * (std::pow(a / 6.375, 9) - std::pow(a / rc, 9)) - c * std::pow(a / 6.375, 3));
    for (double start : {rc, 6.625})
    {
        const std::array bonds{BondDrift{0, 1, {start, 0, 0}, {6.375, 0, 0}},
                               BondDrift{0, 2, {0, 6.375, 0}, {0, start, 0}}};
        for (int order : {8, 16})
        {
            const auto work = integrate_eam(copper, BondPath(3, bonds, 2, 5.85, rc, 6.8), order);
            // At start=6.625 one arm leaves exactly when the other enters.
            expect_work(work[0], 0, 0, 0);
            expect_work(work[1], jump, raw - jump, -.020252398630205993);
            expect_work(work[2], -jump, jump - raw, .020252398630205993);
        }
    }
}

TEST(EamWork, IntegrateEamIncludesTransientBondsWithTwoExteriorEndpoints)
{
    // The moving arm meets rc at y = +/-2.5. At these times the other arm
    // has lengths 2.625 and 3.875, giving different one-sided embedding jumps.
    const std::array bonds{BondDrift{0, 1, {6, -3, 0}, {6, 3, 0}}, BondDrift{0, 2, {-2.5, 0, 0}, {-4, 0, 0}}};
    const auto entry = [](double r) {
        return -eps * c * (std::sqrt(std::pow(a / r, 6) + std::pow(a / rc, 6)) - std::pow(a / r, 3));
    };
    const double jump = entry(2.625) - entry(3.875);
    const double delta =
        eps * (.5 * (std::pow(a / 4, 9) - std::pow(a / 2.5, 9)) - c * (std::pow(a / 4, 3) - std::pow(a / 2.5, 3)));
    for (int order : {8, 16})
    {
        const auto work = integrate_eam(copper, BondPath(3, bonds, 2, 5.85, rc, 6.8), order);
        expect_work(work[0], jump, delta - jump, delta);
        expect_work(work[1], 0, 0, 0);
        expect_work(work[2], 0, delta, delta);
    }
}

TEST(EamWork, IntegrateEamRetainsTheInteriorLimitWhenQuadraturePointsRoundToCutoff)
{
    // Over one ulp, the integral agrees with the one-sided analytic slope
    // times the displacement to O(ulp^2). Endpoint energy subtraction loses bits.
    const double r = std::nextafter(rc, 0.);
    const double slope = eps / rc * (3 * c * std::pow(a / rc, 3) - 4.5 * std::pow(a / rc, 9));
    const std::array bonds{BondDrift{0, 1, {r, 0, 0}, {rc, 0, 0}}};
    for (const auto& value : integrate_eam(copper, BondPath(2, bonds, 2, 5.85, rc, 6.8), 16))
    {
        EXPECT_NEAR(value.raw, slope * (rc - r), 1e-30);
        EXPECT_NEAR(value.jump, eps * c * std::pow(a / rc, 3), 1e-15);
    }
}

TEST(EamWork, IntegrateEamIntegratesTwoEntriesWithinTheLastTimeUlp)
{
    // Two entries in the last ulp of path time. One arm moves h inside,
    // then both move h while the embedding slope is smaller by sqrt(2).
    const double h = rc - std::nextafter(rc, 0.);
    const std::array bonds{BondDrift{0, 1, {9000, 0, 0}, {rc - h, 0, 0}},
                           BondDrift{0, 2, {0, 9000, 0}, {0, rc - 2 * h, 0}}};
    const BondPath path(3, bonds, 2, 5.85, rc, 6.8);
    ASSERT_EQ(path.events().size(), 4u);
    ASSERT_EQ(path.events()[2].time, 1);
    ASSERT_EQ(path.events()[3].time, 1);
    ASSERT_LT(path.events()[2].offset, path.events()[3].offset);
    const double pair = -4.5 * eps / rc * std::pow(a / rc, 9);
    const double embedding = 3 * eps * c / rc * std::pow(a / rc, 3);
    const auto work = integrate_eam(copper, path, 8);
    EXPECT_NEAR(work[0].raw, -h * (3 * pair + (1 + std::sqrt(2.)) * embedding), 1e-30);
    EXPECT_NEAR(work[1].raw, -h * (pair + embedding), 1e-30);
    EXPECT_NEAR(work[2].raw, -2 * h * (pair + embedding), 1e-30);
}

TEST(EamWork, IntegrateEamSeparatesHardCrossingsWithTheSameRoundedTime)
{
    // The first arm exits about 1e-16/13 before t=1/2. The second enters at 1/2.
    // Each leaf gains or loses exactly one unweighted embedding term.
    const std::array bonds{BondDrift{0, 1, {6, 1e-8, 0}, {7, 1e-8, 0}}, BondDrift{0, 2, {0, 7, 0}, {0, 6, 0}}};
    const BondPath path(3, bonds, 2, 5.85, rc, 6.8);
    ASSERT_EQ(path.events().size(), 4u);
    ASSERT_EQ(path.events()[1].time, path.events()[2].time);
    ASSERT_LT(path.events()[1].offset, path.events()[2].offset);
    const auto work = integrate_eam(copper, path, 8);
    expect_work(work[0], 0, 0, 0);
    EXPECT_NEAR(work[1].jump, eps * c * std::pow(a / rc, 3), 1e-15);
    EXPECT_NEAR(work[2].jump, -eps * c * std::pow(a / rc, 3), 1e-15);
}

TEST(EamWork, IntegrateEamLeavesIsolatedStaticAndNoninteractingSitesAtZero)
{
    const std::array bonds{BondDrift{0, 1, {rc, 0, 0}, {rc, 0, 0}}, BondDrift{0, 2, {0, 0, 3}, {0, 0, 3}},
                           BondDrift{1, 3, {0, 6.75, 0}, {0, 7, 0}}, BondDrift{2, 3, {rc, -.25, 0}, {rc, .25, 0}}};
    for (const auto& path : {BondPath(5, {}, 2, 5.85, rc, 6.8), BondPath(5, bonds, 2, 5.85, rc, 6.8)})
    {
        const auto work = integrate_eam(copper, path, 16);
        ASSERT_EQ(work.size(), 5u);
        for (const auto& value : work)
            expect_work(value, 0, 0, 0);
    }
}

TEST(EamWork, IntegrateEamRejectsUnsupportedOrderOverflowAndAnUnresolvedWindow)
{
    const BondPath empty(2, {}, 2, 5.85, rc, 6.8);
    for (int order : {-8, 0, 4, 12, 32})
        EXPECT_THROW((void)integrate_eam(copper, empty, order), std::invalid_argument);
    const BondPath tiny(2, std::array{BondDrift{0, 1, {1e-40, 0, 0}, {1e-40, 0, 0}}}, 1e-41, 5.85, rc, 6.8);
    EXPECT_THROW((void)integrate_eam(copper, tiny, 16), std::invalid_argument);
    const BondPath narrow(2, std::array{BondDrift{0, 1, {6.625, 0, 0}, {6.375, 0, 0}}}, 2, std::nextafter(rc, 0.), rc,
                          6.8);
    EXPECT_THROW((void)integrate_eam(copper, narrow, 8), std::invalid_argument);
}

TEST(EamWork, IntegrateEamResolvesAnAlmostIsolatedSite)
{
    // The first-neighbor formula now has background density b = w(6.4999999)*(a/6.4999999)^6.
    // Replace sqrt(w)*(a/r)^3 by sqrt(b + w*(a/r)^6) - sqrt(b), using w=1 for the hard cutoff.
    const std::array bonds{BondDrift{0, 1, {6.625, 0, 0}, {6.375, 0, 0}},
                           BondDrift{0, 2, {0, 6.4999999, 0}, {0, 6.4999999, 0}}};
    const BondPath path(3, bonds, 2, 5.85, rc, 6.8);
    for (int order : {8, 16})
    {
        const auto work = integrate_eam(copper, path, order);
        expect_work(work[0], -.034645388930248705, -.0035933819615791486, -.020252398614245324);
    }
}

TEST(EamWork, IntegrateEamRejectsAnUnresolvedSwitchEvenWithoutEvents)
{
    // The true radii differ inside the window, but both round to the same double.
    // Checking the quadrature against rounded endpoint energies alone misses the change.
    const std::array bonds{BondDrift{0, 1, {6, 2.499999999999999, 0}, {6, 2.4999999999999987, 0}}};
    const BondPath path(2, bonds, 2, std::nextafter(rc, 0.), rc, 6.8);
    ASSERT_TRUE(path.events().empty());
    for (int order : {8, 16})
        EXPECT_THROW((void)integrate_eam(copper, path, order), std::invalid_argument);
    const BondPath resolved(2, bonds, 2, rc - rc / 4096, rc, 6.8);
    EXPECT_NO_THROW((void)integrate_eam(copper, resolved, 8));
}
