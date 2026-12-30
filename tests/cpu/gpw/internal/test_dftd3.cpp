#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

using ATV::cpu::gpw::dftd3_pbe_bj;

TEST(Dftd3, Dftd3PbeBjGrimmeTriangles)
{
    ATV::dispersion::D3Params params;
    params.c6ab[1][1] = {{1, 0, 0}};
    params.r0ab[1][1] = 0; // Undamped unit C9, s6 = s8 = 0.
    const double cell[]{2, 10, 10};
    const auto triangle = dftd3_pbe_bj({1, 1, 1}, {{0, 0, 0}, {2, 0, 0}, {1, std::numbers::sqrt3, 0}}, cell, false,
                                       params, 4.1, 0, 0, 0, 1, false, true);
    EXPECT_NEAR(triangle.energy, (1 + 3. / 8) / 512, 1e-16);
    // A chain with only consecutive triples: one collinear triple per site.
    // Self-image forces cancel but scaling the chain gives Wxx = 9 E.
    const auto chain = dftd3_pbe_bj({1}, {{0, 0, 0}}, cell, true, params, 4.1, 0, 0, 0, 1, false, true);
    EXPECT_NEAR(chain.energy, -2. / 4096, 1e-16);
    EXPECT_NEAR(chain.forces[0][0], 0, 1e-16);
    EXPECT_NEAR(chain.virial[0], 9 * chain.energy, 1e-16);
    const double doubled[]{4, 10, 10};
    const auto two = dftd3_pbe_bj({1, 1}, {{0, 0, 0}, {2, 0, 0}}, doubled, true, params, 4.1, 0, 0, 0, 1, false, true);
    EXPECT_NEAR(two.energy, 2 * chain.energy, 1e-16);
}

TEST(Dftd3, Dftd3PbeBjGrimmeCoordinationGradient)
{
    const ATV::dispersion::D3Params params;
    const double cell[]{12, 12, 12};
    const auto solve = [&](double x, double shear = 0) {
        return dftd3_pbe_bj({8, 1, 1}, {{0, 0, 0}, {x, shear * x, 0}, {-1 + 3 * shear, 3 - shear, 0}}, cell, false,
                            params, 10, 0, 0, 0, 1, false, true);
    };
    constexpr double h = 1e-5;
    EXPECT_NEAR(solve(2.5).forces[1][0], (solve(2.5 - h).energy - solve(2.5 + h).energy) / (2 * h), 1e-13);
    EXPECT_NEAR(solve(2.5).virial[3], (solve(2.5, -h).energy - solve(2.5, h).energy) / (2 * h), 1e-13);
}

TEST(Dftd3, ThreeBodyVirialIsTheStrainDerivative)
{
    const ATV::dispersion::D3Params params;
    const double cell[]{12, 12, 12};
    // Stretch along x (0) or shear xy (3).
    const auto solve = [&](bool three_body, double stretch, double shear) {
        std::vector<std::array<double, 3>> r{{0, 0, 0}, {4.5, 0.5, 0}, {-1, 4, 1}, {1.5, 1, 4.2}};
        for (auto& x : r)
            x = {x[0] * (1 + stretch) + shear * x[1], x[1] + shear * x[0], x[2]};
        return ATV::cpu::gpw::dftd3_pbe({8, 11, 17, 8}, r, cell, false, params, 40, three_body);
    };
    EXPECT_GT(std::abs(solve(true, 0, 0).energy - solve(false, 0, 0).energy), 1e-7);
    constexpr double h = 1e-5;
    for (const bool three_body : {false, true})
    {
        SCOPED_TRACE(three_body);
        const auto term = solve(three_body, 0, 0);
        EXPECT_NEAR(term.virial[0], (solve(three_body, -h, 0).energy - solve(three_body, h, 0).energy) / (2 * h),
                    1e-10);
        EXPECT_NEAR(term.virial[3], (solve(three_body, 0, -h).energy - solve(three_body, 0, h).energy) / (2 * h),
                    1e-10);
    }
}

namespace ATV::cpu::gpw
{
TEST(D3BJPair, RadialReturnsDampedSixthAndEighthPowersAndSlope)
{
    // Becke–Johnson rational damping, doi:10.1002/jcc.21759.
    // C8/C6=4, a1=1/2, a2=1 gives d=2 Bohr. At r=d both terms
    // have denominator 2*d^n and (d/dr)/r scales each by -n/(2*d^2).
    const auto term = D3BJPair{4, 0.5, 1}.radial(4, 1, 0.5);
    EXPECT_DOUBLE_EQ(term.value, 1.0 / 128 + 1.0 / 256);
    EXPECT_DOUBLE_EQ(term.slope, -0.75 / 128 - 1.0 / 256);
}

TEST(D3MolecularWorkspace, EvaluateSwitchesEnergyAndRadialForceTogether)
{
    D3MolecularWorkspace w;
    w.resize(2);
    w.z = {1, 1};
    w.pos = {{{0, 0, 0}}, {{49.975, 0, 0}}};
    std::vector<std::array<double, 3>> forces(2);
    double energy = 0.0;
    const auto& ref = d3_molecular_reference();
    w.evaluate(ref, 1, 0, 0, 1, 25, 50, energy, forces);
    const double full = energy;
    const double radial = forces[1][0];
    ASSERT_LT(full, 0);
    w.evaluate(ref, 1, 0, 0, 1, 25, 50, energy, forces, nullptr, .05);
    // At the midpoint s=1/2 and ds/dr=-15/(8 width).
    EXPECT_NEAR(energy, full / 2, 1e-21);
    EXPECT_NEAR(forces[1][0], radial / 2 + full * 1.875 / .05, 1e-19);
    EXPECT_DOUBLE_EQ(forces[0][0], -forces[1][0]);
    w.pos[1][0] = 50;
    w.evaluate(ref, 1, 0, 0, 1, 25, 50, energy, forces, nullptr, .05);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(forces[1][0], 0);
}

/// Helium has one reference state, so its C6 does not depend on the
/// coordination and a cluster is the sum of its pairs.
TEST(D3MolecularWorkspace, EvaluateSumsPairsWithinCutoff)
{
    constexpr int n = 125;
    D3MolecularWorkspace cluster;
    cluster.resize(n);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / 25;
        const double e = 0.4 * std::sin(12.9 * i);
        cluster.z[i] = 2;
        cluster.pos[i] = {6. * (i % 5) + e, 6. * (i / 5 % 5) - e, 6. * layer + e};
    }
    std::vector<std::array<double, 3>> forces(n);
    double energy = 0;
    const auto& ref = d3_molecular_reference();
    cluster.evaluate(ref, 1, 1, .4, 4, 9, 14, energy, forces);
    D3MolecularWorkspace pair;
    pair.resize(2);
    pair.z = {2, 2};
    std::vector<std::array<double, 3>> pair_forces(2);
    std::vector<std::array<double, 3>> expected(n);
    double sum = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < i; ++j)
        {
            double e = 0;
            pair.pos = {cluster.pos[i], cluster.pos[j]};
            pair.evaluate(ref, 1, 1, .4, 4, 9, 14, e, pair_forces);
            sum += e;
            for (int d = 0; d < 3; ++d)
            {
                expected[i][d] += pair_forces[0][d];
                expected[j][d] += pair_forces[1][d];
            }
        }
    }
    ASSERT_LT(sum, 0);
    EXPECT_NEAR(energy, sum, 1e-13);
    for (int i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(forces[i][d], expected[i][d], 1e-15);
    }
}

TEST(D3MolecularWorkspace, EvaluateRejectsCoincidentAtoms)
{
    D3MolecularWorkspace w;
    w.resize(2);
    w.z = {1, 1};
    std::vector<std::array<double, 3>> forces(2);
    double energy = 0;
    EXPECT_THROW(w.evaluate(d3_molecular_reference(), 1, 1, .4, 4, 40, 60, energy, forces), std::invalid_argument);
}
} // namespace ATV::cpu::gpw

TEST(D3PeriodicWorkspace, EvaluateCountsRotatedSelfImagesAndRepeatedOwners)
{
    using namespace ATV;
    using namespace ATV::cpu;
    // Grimme D3 He-He has one reference, C6 = 1.5583. With R0 set to
    // zero the collinear ATM law gives -2 C6^(3/2)/(2*2*4)^3 per site.
    // Only consecutive triples fit. W = 9 E u (x) u along u=(3,4,0)/5.
    dispersion::D3Params params;
    params.r0ab[2][2] = 0.;
    constexpr double bohr = units::kBohrInAngstrom;
    constexpr double cutoff = 4.1;
    for (const int n : {1, 2, 3})
    {
        Frame f(n);
        auto cell = Mat3::diagonal(1.2 * n, 6., 10.);
        cell(1, 0) = 1.6 * n;
        cell(0, 1) = -8.;
        f.box.set_cell(cell * bohr);
        for (int i = 0; i < n; ++i)
        {
            f.span(kAtom_x)[i] = 1.2 * i * bohr;
            f.span(kAtom_y)[i] = 1.6 * i * bohr;
            f.span(kAtom_z)[i] = 0;
        }
        FramePairs rows(f, cutoff * bohr, NeighborListMode::Full);
        const double heights[]{2. * n, 10., 10.};
        ATV::cpu::gpw::AtmWorkspace atm;
        atm.resize(n, heights, cutoff);
        ATV::cpu::gpw::D3PeriodicWorkspace work;
        work.resize(n);
        const std::vector<int> helium(n, 2);
        const auto& answer = work.evaluate(rows.context(), helium, params, cutoff, 0, 0, 0, 1, &atm, true);
        const double energy = -2. * n * std::pow(1.5583, 1.5) / 4096.;
        EXPECT_NEAR(answer.energy, energy, 1e-15);
        EXPECT_NEAR(answer.virial[0], 9 * energy * .36, 1e-15);
        EXPECT_NEAR(answer.virial[1], 9 * energy * .64, 1e-15);
        EXPECT_NEAR(answer.virial[3], 9 * energy * .96, 1e-15);
        for (const auto& force : answer.forces)
        {
            for (double component : force)
                EXPECT_NEAR(component, 0., 1e-15);
        }
    }
}
