#include "atomiverse/cpu/potentials/pair_local_density.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::PairLocalDensity;
namespace pt = atv_test::potentials;

TEST(PairLocalDensity, ConstructorRejectsInvalidWindows)
{
    const double inf = std::numeric_limits<double>::infinity();
    using Windows = std::vector<PairLocalDensity::Window>;
    EXPECT_THROW(PairLocalDensity(Windows{}), std::invalid_argument);
    for (const auto& invalid : Windows{{-1, 2, {0}, {0}, 0, 1, {1, 2}},
                                       {2, 2, {0}, {0}, 0, 1, {1, 2}},
                                       {1, inf, {0}, {0}, 0, 1, {1, 2}},
                                       {0, 1e-200, {0}, {0}, 0, 1, {1, 2}},
                                       {1, 2, {}, {0}, 0, 1, {1, 2}},
                                       {1, 2, {0}, {-1}, 0, 1, {1, 2}},
                                       {1, 2, {0, 0}, {1}, 0, 1, {1, 2}},
                                       {1, 2, {0}, {1}, 1, 1, {1, 2}},
                                       {1, 2, {0}, {1}, 0, inf, {1, 2}},
                                       {1, 2, {0}, {1}, 0, 1, {1}},
                                       {1, 2, {0}, {1}, 0, 1, {1, inf}}})
    {
        EXPECT_THROW(PairLocalDensity(Windows{invalid}), std::invalid_argument);
    }
}

TEST(PairLocalDensity, NeighborCutoffCoversAllWindows)
{
    const PairLocalDensity pair({{0, 5, {1}, {0}, 0, 1, {1, 2}}, {1, 3, {0}, {1}, 0, 2, {2, 3, 4}}});
    EXPECT_DOUBLE_EQ(pair.neighbor_cutoff(), 5);
    EXPECT_EQ(pair.windows().size(), 2u);
}

TEST(PairLocalDensity, LaunchIncludesIsolatedCentersAndClampsBothTails)
{
    // A single active center has rho=1 on the plateau and rho=0
    // at and beyond the outer radius. Both tangents are horizontal.
    for (int distance : {0, 1, 2, 4, 5})
    {
        cpu::Frame f(3);
        f.box = cpu::Box::cubic(20);
        f.span(kAtom_x)[1] = distance;
        f.span(kAtom_type)[0] = 0;
        f.span(kAtom_type)[1] = 1;
        f.span(kAtom_type)[2] = 300;
        PairLocalDensity pair({{2, 4, {0}, {1}, .25, .75, {3, 8}}});
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, f, energy, stress);
        EXPECT_DOUBLE_EQ(energy, distance <= 2 ? 8 : 3);
        EXPECT_DOUBLE_EQ(pair.channel_energies().at(0), energy);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 0);
        EXPECT_DOUBLE_EQ(stress.trace(), 0);
    }
}

TEST(PairLocalDensity, LaunchCountsBothCentersAtGridEndpoints)
{
    // At r = 5 both weights are 1/2. The two windows sample opposite
    // endpoints, with horizontal tangents even though dw/dr is nonzero.
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_x)[1] = 5;
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 0;
    PairLocalDensity pair({{1, 7, {0}, {0}, 0, .5, {1, 3}}, {1, 7, {0}, {0}, .5, 2, {4, 8}}});
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, 14);
    EXPECT_DOUBLE_EQ(pair.channel_energies().at(0), 6);
    EXPECT_DOUBLE_EQ(pair.channel_energies().at(1), 8);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 0);
    EXPECT_DOUBLE_EQ(stress.trace(), 0);
}

TEST(PairLocalDensity, LaunchHonorsIndependentForceAndStressRequests)
{
    pt::expect_force_and_stress_requests_independent(PairLocalDensity({{1, 6, {0, 1}, {1}, 0, 12, {1, 3, -2}}}));
}

TEST(PairLocalDensity, LaunchUsesOnlySelectedDirection)
{
    // r²=25 midway between 1 and 49 gives w=1/2. Two clamped knots
    // give F=3w²-2w³, F'=3/2 and -2 F' dw/ds=3/32.
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_x)[1] = 5;
    f.span(kAtom_type)[0] = 51;
    f.span(kAtom_type)[1] = 7;
    PairLocalDensity pair({{1, 7, {7}, {51}, 0, 1, {0, 1}}});
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, f, energy, stress);
    EXPECT_DOUBLE_EQ(energy, .5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -15. / 32);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 15. / 32);
    EXPECT_DOUBLE_EQ(stress.v[0], 75. / 32);
}
} // namespace
