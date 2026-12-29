#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/rpmd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

#include "../../support/model_surfaces.h"
using ATV::cpu::BondHarmonic;
using ATV::cpu::path::Rpmd;

namespace
{
/// Two atoms of mass 1 and 2 in the trap V = 2 r^2 / 2.
atv_test::FrameFunction trap()
{
    return atv_test::FrameFunction{[](ATV::cpu::Frame& f) {
        constexpr std::array x{ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z};
        constexpr std::array g{ATV::kAtom_fx, ATV::kAtom_fy, ATV::kAtom_fz};
        for (int d = 0; d < 3; ++d)
        {
            for (int i = 0; i < f.nlocal(); ++i)
            {
                const double q = f.span(x[d])[i];
                f.meta.get(ATV::kEnergy) += q * q;
                f.span(g[d])[i] -= 2 * q;
            }
        }
    }};
}
std::vector<ATV::cpu::Frame> spread_beads()
{
    std::vector<ATV::cpu::Frame> beads(4, ATV::cpu::Frame(2));
    for (int b = 0; b < 4; ++b)
    {
        for (int i = 0; i < 2; ++i)
        {
            beads[b].span(ATV::kAtom_tag)[i] = i + 1;
            beads[b].span(ATV::kAtom_mass)[i] = i + 1;
            beads[b].span(ATV::kAtom_x)[i] = .3 + .1 * b * (i + 1);
            beads[b].span(ATV::kAtom_vy)[i] = .2 - .1 * b;
        }
    }
    return beads;
}

ATV::cpu::Frame skew_bead(double x, double y, double tilt = 3)
{
    using namespace ATV;
    auto h = Mat3::diagonal(8, 8, 8);
    h(0, 1) = tilt;
    h(0, 2) = 1;
    h(1, 2) = 2;
    cpu::Frame f(1);
    f.box = cpu::Box(h);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_x)[0] = 1.5 + x;
    f.span(kAtom_y)[0] = 1 + y;
    f.span(kAtom_z)[0] = 1;
    return f;
}
} // namespace

TEST(Rpmd, ConstructorRejectsInvalidSpringOrTime)
{
    EXPECT_THROW(Rpmd(1, 1, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(2, 0, 1), std::invalid_argument);
    EXPECT_THROW(Rpmd(2, 1, 0), std::invalid_argument);
}

TEST(Rpmd, InitializeRequiresOneFramePerBead)
{
    Rpmd ring(3, 1, .1);
    EXPECT_THROW(ring.initialize({}), std::invalid_argument);
}
TEST(Rpmd, RunRejectsInvalidMassAndGeometry)
{
    ATV::cpu::Frame frame(1);
    Rpmd ring(2, 1, .1);
    frame.span(ATV::kAtom_mass)[0] = 0;
    EXPECT_THROW(ring.run(frame, 0), std::invalid_argument);
    frame.span(ATV::kAtom_mass)[0] = 1;
    frame.span(ATV::kAtom_x)[0] = NAN;
    EXPECT_THROW(ring.run(frame, 0), std::invalid_argument);
}
TEST(Rpmd, SetEvaluatorRejectsIncompatibleTrap)
{
    Rpmd ring(2, 1, .1, 1);
    EXPECT_THROW(ring.set_evaluator(BondHarmonic{{1}, {1}}), std::invalid_argument);
}

TEST(Rpmd, RunCountsBothExplicitPeriodicLinks)
{
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(8.);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 2;
    auto other = f;
    other.span(kAtom_image)[0] = 1;
    Rpmd ring(2, 1, .001);
    auto shifted = cpu::PairLJCut{1., 1., 2.5};
    shifted.set_energy_shift(false);
    ring.set_evaluator(shifted);
    ring.set_neighbor(cpu::NeighborList<>{2.5, .3});
    ring.initialize({f, other});
    ring.run(f, 0);
    const double omega = 4 * std::numbers::pi;
    EXPECT_NEAR(ring.spring(), 2 * omega * omega * 64, 1e-9);
    EXPECT_EQ(ring.bead(1).span(kAtom_image)[0], 1);
    EXPECT_DOUBLE_EQ(f.span(kAtom_x)[0], 4.);
}

// Two equal links at unit mass and temperature give S = (4 pi)^2 |link|^2.
TEST(Rpmd, RunUsesFullLatticeForExplicitImages)
{
    auto f = skew_bead(0, 0);
    auto other = skew_bead(5.25, 3.5);
    auto image = other.span(ATV::kAtom_image);
    image[0] = 1;
    image[1] = -1;
    image[2] = 1;
    Rpmd ring(2, 1, .001);
    ring.initialize({f, other});
    ring.run(f, 0);
    // H (1,-1,1) = (6,-6,8).
    EXPECT_NEAR(ring.spring(), 31079.384259030387, 1e-9);
    EXPECT_DOUBLE_EQ(f.span(ATV::kAtom_x)[0], 10.125);
    EXPECT_EQ(f.span(ATV::kAtom_image)[1], -1);
}

TEST(Rpmd, RunFindsNearestCartesianLink)
{
    auto f = skew_bead(0, 0);
    Rpmd ring(2, 1, .001);
    ring.initialize({f, skew_bead(5.25, 3.5)}, true);
    ring.run(f, 0);
    // Fractional rounding leaves d unchanged. Subtracting a gives (-2.75,3.5,0).
    EXPECT_NEAR(ring.spring(), 3128.6645951453265, 1e-9);
    EXPECT_EQ(ring.bead(1).span(ATV::kAtom_image)[0], -1);
}

TEST(Rpmd, RunFindsDistantImageUnderLargeShear)
{
    auto f = skew_bead(0, 0, 83);
    Rpmd ring(2, 1, .001);
    ring.initialize({f, skew_bead(35.5, 3.5, 83)}, true);
    ring.run(f, 0);
    // d + 6a - b = (0.5,-4.5,0). The centroid is (1.75,-1.25,1).
    EXPECT_NEAR(ring.spring(), 3237.230243557309, 1e-9);
    EXPECT_EQ(f.span(ATV::kAtom_image)[0], 2);
    EXPECT_EQ(f.span(ATV::kAtom_image)[1], -1);
}

TEST(Rpmd, RunRejectsTiedTriclinicClosingLink)
{
    auto f = skew_bead(0, 0);
    Rpmd ring(3, 1, .001);
    ring.initialize({f, skew_bead(2, .5), skew_bead(4, 1)}, true);
    EXPECT_THROW(ring.run(f, 0), std::invalid_argument);
}

TEST(Rpmd, RunRejectsTriclinicWinding)
{
    auto f = skew_bead(0, 0);
    Rpmd ring(3, 1, .001);
    ring.initialize({f, skew_bead(3, 0), skew_bead(6, 0)}, true);
    EXPECT_THROW(ring.run(f, 0), std::invalid_argument);
}

TEST(Rpmd, SetSlowEvaluatorRejectsInvalidGroups)
{
    const BondHarmonic bond{{1}, {0}};
    Rpmd ring(4, 1, .1);
    for (int count : {-1, 0, 2, 5})
        EXPECT_THROW(ring.set_slow_evaluator(bond, count), std::invalid_argument);
    EXPECT_THROW(Rpmd(4, 1, .1, 1).set_slow_evaluator(bond, 1), std::invalid_argument);
    ring.set_slow_evaluator(bond, 3);
    EXPECT_THROW(ring.set_slow_evaluator(bond, 1), std::invalid_argument);
}

TEST(Rpmd, RunWithAnyEvaluatorConvergesToExactTrapToSecondOrder)
{
    using namespace ATV;
    auto final_beads = [](Rpmd& ring, int steps) {
        cpu::Frame f = spread_beads()[0];
        ring.initialize(spread_beads());
        ring.run(f, steps);
        std::vector<double> x;
        for (int b = 0; b < 4; ++b)
        {
            for (int i = 0; i < 2; ++i)
                x.push_back(ring.bead(b).span(kAtom_x)[i]);
        }
        return x;
    };
    Rpmd exact(4, 1, .8, 2);
    const auto reference = final_beads(exact, 1);
    auto error = [&](int steps, int contracted) {
        Rpmd ring(4, 1, .8 / steps);
        if (contracted)
        {
            ring.set_slow_evaluator(trap(), contracted);
        }
        else
        {
            ring.set_evaluator(trap());
        }
        const auto x = final_beads(ring, steps);
        double worst = 0;
        for (size_t i = 0; i < x.size(); ++i)
            worst = std::max(worst, std::abs(x[i] - reference[i]));
        return worst;
    };
    // P projected beads leave the forces as they are.
    for (int contracted : {0, 4})
    {
        const double coarse = error(100, contracted);
        const double fine = error(200, contracted);
        EXPECT_LT(coarse, 1e-3);
        EXPECT_GT(coarse / fine, 3.5);
        EXPECT_LT(coarse / fine, 4.5);
    }
}

TEST(Rpmd, SetEvaluatorAddsTerms)
{
    using namespace ATV;
    auto potential = [](int terms) {
        Rpmd ring(4, 1, .1);
        for (int i = 0; i < terms; ++i)
            ring.set_evaluator(trap());
        ring.initialize(spread_beads());
        cpu::Frame f = spread_beads()[0];
        ring.run(f, 0);
        EXPECT_THROW(ring.set_evaluator(trap()), std::logic_error);
        return ring.potential();
    };
    EXPECT_GT(potential(1), 0);
    EXPECT_DOUBLE_EQ(potential(2), 2 * potential(1));
}

TEST(Rpmd, RunAfterFailedEvaluationThrows)
{
    using namespace ATV;
    int calls = 0;
    Rpmd ring(2, 1, .1);
    ring.set_evaluator(atv_test::FrameFunction{[&](cpu::Frame&) {
        if (++calls > 5)
            throw std::domain_error("no forces");
    }});
    cpu::Frame f = spread_beads()[0];
    ring.run(f, 1);
    EXPECT_THROW(ring.run(f, 1), std::domain_error);
    EXPECT_EQ(ring.steps(), 1);
    EXPECT_THROW(ring.run(f, 1), std::logic_error);
}

TEST(Rpmd, SetLocalPileValidatesSettingsAndLocksAtZeroSteps)
{
    Rpmd ring(4, .8, .002);
    EXPECT_FALSE(ring.tau_centroid());
    EXPECT_FALSE(ring.pile_seed());
    for (double tau : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(ring.set_local_pile(tau), std::invalid_argument);
    EXPECT_THROW(Rpmd(4, .8, .002, 1.).set_local_pile(.04), std::invalid_argument);
    ring.set_local_pile(.04);
    EXPECT_EQ(ring.pile_seed(), 1U);
    ring.set_local_pile(.02, 41);
    EXPECT_EQ(ring.tau_centroid(), .02);
    EXPECT_EQ(ring.pile_seed(), 41U);
    auto frame = spread_beads().front();
    EXPECT_THROW(ring.run(frame, 0), std::invalid_argument);
    ring.set_evaluator(trap());
    ring.run(frame, 0);
    EXPECT_THROW(ring.set_local_pile(.02, 42), std::logic_error);
}

TEST(Rpmd, RunPlacesFirstPileDrawBeforeThePositionDrift)
{
    // Ceriotti et al., JCP 133, 124104 (2010), Eqs. 26-36. For a uniform
    // start the centroid drifts with the first OU draw plus a half-kick.
    // Seed 41, first Box-Muller draw of the centroid stream.
    auto frame = spread_beads().front();
    Rpmd ring(2, .8, .002);
    ring.set_evaluator(trap());
    ring.set_local_pile(.04, 41);
    ring.run(frame, 1);
    constexpr double xi = -.0805890976061832;
    const double drift = std::sqrt(.8 * -std::expm1(-.002 / .04)) * xi - .001 * 2 * .3;
    EXPECT_NEAR(frame.span(ATV::kAtom_x)[0], .3 + .002 * drift, 1e-12);
}
