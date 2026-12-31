/// @file tests/cpu/multiscale/internal/test_weighted_eam.cpp
#include "atomiverse/cpu/multiscale/internal/weighted_eam.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include "atomiverse/core/internal/scope_exit.h"
#include <omp.h>
#endif

#include <gtest/gtest.h>

using ATV::Vec3;
using ATV::cpu::EAMPotential;
using ATV::cpu::multiscale::internal::check_projected_step;
using ATV::cpu::multiscale::internal::EAMSite;
using ATV::cpu::multiscale::internal::projected_stiffness;
using ATV::cpu::multiscale::internal::SiteBond;
using ATV::cpu::multiscale::internal::WeightedEAM;

namespace
{

// Sutton & Chen, Philos. Mag. Lett. 61, 139 (1990), Cu (n = 9, m = 6).
const EAMPotential copper(molrs::Element::Cu, "sutton-chen");
constexpr double a = 3.61, eps = .012382, c = 39.432;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

const std::array dimer{Vec3{0, 0, 0}, Vec3{a, 0, 0}};
constexpr std::array free_tip{0., 1.};
constexpr std::array unit_mass{1.};

std::vector<double> unit_matrix(std::size_t n)
{
    std::vector<double> matrix(n * n);
    for (std::size_t i = 0; i < n; ++i)
        matrix[i * n + i] = 1.;
    return matrix;
}

void expect_vector(const Vec3& actual, const Vec3& expected)
{
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(actual[d], expected[d], 1e-13);
}

// 8128 bonds in an 8 x 4 x 4 cluster, then 65 mutually isolated dimers.
// The last dimer is the only bond in the final block.
constexpr int site_count = 128 + 2 * 65;

std::vector<SiteBond> dense_bonds()
{
    const auto position = [](int i) {
        const int z = i / 32;
        return Vec3{(i % 8) * a / 4, (i / 8 % 4) * a / 4, z * a / 4};
    };
    std::vector<SiteBond> bonds;
    for (int i = 0; i < 128; ++i)
    {
        for (int j = i + 1; j < 128; ++j)
            bonds.push_back({i, j, position(j) - position(i)});
    }
    for (int i = 128; i < site_count; i += 2)
        bonds.push_back({i, i + 1, {a, 0, 0}});
    return bonds;
}

auto site_bits(const EAMSite& site)
{
    const auto& f = site.force;
    const auto& q = site.current;
    return std::bit_cast<std::array<std::uint64_t, 8>>(
        std::array{site.density, site.energy, f[0], f[1], f[2], q[0], q[1], q[2]});
}

#ifdef _OPENMP
auto use_fixed_team(int threads)
{
    const int previous = omp_get_max_threads();
    const int dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    return ATV::detail::ScopeExit([previous, dynamic] {
        omp_set_num_threads(previous);
        omp_set_dynamic(dynamic);
    });
}
#endif

} // namespace

TEST(WeightedEAM, ConstructorRejectsInvalidSizeOrRange)
{
    for (int count : {-1, 0, 1, 4097})
        EXPECT_THROW(WeightedEAM(copper, count, 6.5, 0), std::invalid_argument);
    for (double cutoff : {-1., 0., 1e-60, 1e200, infinity, nan_value})
        EXPECT_THROW(WeightedEAM(copper, 2, cutoff, 0), std::invalid_argument);
    for (double width : {-1., 7., infinity, nan_value})
        EXPECT_THROW(WeightedEAM(copper, 2, 6.5, width), std::invalid_argument);
    EXPECT_NO_THROW(WeightedEAM(copper, 4096, 6.5, 6.5));
    EXPECT_NO_THROW(WeightedEAM(copper, 2, 6.5, 6.5 / 4096));
    EXPECT_THROW(WeightedEAM(copper, 2, 6.5, std::nextafter(6.5 / 4096, 0.)), std::invalid_argument);
}

TEST(WeightedEAM, EvaluateResolvesBothEmbeddingSlopesAtAnUnweightedNeighbor)
{
    // Two perpendicular arms of length a. The center has density 2, the tips 1.
    // Per arm the radial site derivative is eps/a * (-9/2 + 3c/sqrt(rho)).
    WeightedEAM kernel(copper, 3, 1.25 * a, 0);
    const std::array bonds{SiteBond{0, 1, {a, 0, 0}}, SiteBond{0, 2, {0, a, 0}}, SiteBond{1, 2, {-a, a, 0}}};
    std::array<EAMSite, 3> sites{};
    const auto result = kernel.evaluate(bonds, std::array{.25, 0., .75}, sites);
    const double p = 1 - std::pow(.8, 9);
    const double center = eps * (p - c * std::numbers::sqrt2);
    const double tip = eps * (.5 * p - c);
    const double bc = eps / a * (-4.5 + 3 * c / std::numbers::sqrt2);
    const double bt = eps / a * (-4.5 + 3 * c);
    const double x = .25 * bc;
    const double y = .25 * bc + .75 * bt;
    EXPECT_NEAR(result.energy, .25 * center + .75 * tip, 1e-14);
    EXPECT_EQ(sites[0].density, 2);
    EXPECT_NEAR(sites[0].energy, center, 1e-14);
    for (int i : {1, 2})
    {
        EXPECT_EQ(sites[i].density, 1);
        EXPECT_NEAR(sites[i].energy, tip, 1e-14);
    }
    expect_vector(sites[0].force, {x, y, 0});
    expect_vector(sites[1].force, {-x, 0, 0});
    expect_vector(sites[2].force, {0, -y, 0});
    expect_vector(sites[0].current, {.25 * bt, -.5 * bt, 0});
    expect_vector(sites[1].current, {.25 * bc, 0, 0});
    expect_vector(sites[2].current, {0, -.5 * bc, 0});
    EXPECT_NEAR(result.virial[0], -a * x, 1e-14);
    EXPECT_NEAR(result.virial[1], -a * y, 1e-14);
}

TEST(WeightedEAM, EvaluateDifferentiatesBothSwitchedTermsAndReturnsShearVirial)
{
    // r = a halfway through a width of 2a gives w = 1/2, a*w' = -15/16.
    WeightedEAM kernel(copper, 2, 2 * a, 2 * a);
    const Vec3 axis{1. / 3, 2. / 3, -2. / 3};
    std::array<EAMSite, 2> sites{};
    const auto result = kernel.evaluate(std::array{SiteBond{0, 1, axis * a}}, std::array{1., 0.}, sites);
    const double p = 1 - 1. / 512;
    const double b = eps / a * (-2.25 - 15. / 32 * p + (3 + 15. / 16) * c / std::numbers::sqrt2);
    EXPECT_NEAR(result.energy, eps * (.25 * p - c / std::numbers::sqrt2), 1e-14);
    for (const auto& site : sites)
    {
        EXPECT_NEAR(site.density, .5, 1e-14);
        EXPECT_NEAR(site.energy, result.energy, 1e-14);
        expect_vector(site.current, axis * b);
    }
    expect_vector(sites[0].force, axis * b);
    expect_vector(sites[1].force, axis * -b);
    constexpr std::array products{1, 4, 4, 2, -2, -4};
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(result.virial[k], -a * b * products[k] / 9, 1e-13);
}

TEST(WeightedEAM, EvaluateClearsIsolatedSitesAndExcludesTheExactCutoff)
{
    WeightedEAM kernel(copper, 2, 4, 0);
    std::array<EAMSite, 2> sites{};
    const std::array ones{1., 1.};
    const auto inside = kernel.evaluate(std::array{SiteBond{0, 1, {std::nextafter(4., 0.), 0, 0}}}, ones, sites);
    EXPECT_LT(inside.energy, 0);
    EXPECT_EQ(sites[0].current.norm_squared(), 0);
    for (double distance : {4., 5.})
    {
        const auto result = kernel.evaluate(std::array{SiteBond{0, 1, {distance, 0, 0}}}, ones, sites);
        EXPECT_EQ(result.energy, 0);
        for (double value : result.virial)
            EXPECT_EQ(value, 0);
        for (const auto& site : sites)
        {
            EXPECT_EQ(site.density, 0);
            EXPECT_EQ(site.energy, 0);
            EXPECT_EQ(site.force.norm_squared(), 0);
            EXPECT_EQ(site.current.norm_squared(), 0);
        }
    }
    EXPECT_EQ(kernel.evaluate({}, ones, sites).energy, 0);
}

TEST(WeightedEAM, EvaluateRejectsInvalidSpansAndFractions)
{
    WeightedEAM kernel(copper, 2, 6.5, .65);
    std::array<EAMSite, 2> sites{};
    EXPECT_THROW((void)kernel.evaluate({}, std::array{1.}, sites), std::invalid_argument);
    EXPECT_THROW((void)kernel.evaluate({}, std::array{1., 1.}, {}), std::invalid_argument);
    for (double weight : {-.01, 1.01, infinity, nan_value})
        EXPECT_THROW((void)kernel.evaluate({}, std::array{1., weight}, sites), std::invalid_argument);
}

TEST(WeightedEAM, EvaluateRejectsMalformedBondsAndOverflowBeforePublishing)
{
    WeightedEAM kernel(copper, 3, 6.5, .65);
    const std::array weights{1., .25, 0.};
    const SiteBond first{0, 2, {a, 0, 0}};
    std::array<EAMSite, 3> sites{};
    sites.fill({1, 2, {3, 4, 5}, {6, 7, 8}});
    // The last two lengths overflow the pair energy and its derivative, respectively.
    for (const auto& bad :
         {SiteBond{-1, 2, {7, 0, 0}}, SiteBond{2, 2, {7, 0, 0}}, SiteBond{1, 0, {7, 0, 0}}, SiteBond{1, 3, {7, 0, 0}},
          first, SiteBond{0, 1, {7, 0, 0}}, SiteBond{1, 2, {0, 0, 0}}, SiteBond{1, 2, {0, nan_value, 0}},
          SiteBond{1, 2, {0, 0, infinity}}, SiteBond{1, 2, {1e200, 0, 0}}, SiteBond{1, 2, {1e-50, 0, 0}},
          SiteBond{1, 2, {1e-31, 0, 0}}})
    {
        EXPECT_THROW((void)kernel.evaluate(std::array{first, bad}, weights, sites), std::invalid_argument);
        for (const auto& site : sites)
        {
            EXPECT_EQ(site.density, 1);
            EXPECT_EQ(site.energy, 2);
            expect_vector(site.force, {3, 4, 5});
            expect_vector(site.current, {6, 7, 8});
        }
    }
    EXPECT_EQ(kernel.evaluate({}, weights, sites).energy, 0);
    EXPECT_EQ(sites[2].force.norm_squared(), 0);
}

TEST(WeightedEAM, EvaluateRecoversFromAnInvalidLastBlockWithoutPublishing)
{
#ifdef _OPENMP
    const auto restore = use_fixed_team(4);
#endif
    WeightedEAM kernel(copper, site_count, 2 * a, 0);
    auto bonds = dense_bonds();
    std::array<double, site_count> weights{};
    weights.fill(.25);
    weights.back() = .75;
    const EAMSite sentinel{1, 2, {3, 4, 5}, {6, 7, 8}};
    std::vector<EAMSite> sites(site_count, sentinel);
    const auto last = bonds.back();
    for (const auto& bad : {bonds[bonds.size() - 2], SiteBond{last.i, last.j, {nan_value, 0, 0}},
                            SiteBond{last.i, last.j, {1e-50, 0, 0}}, SiteBond{last.i, last.j, {1e-31, 0, 0}}})
    {
        bonds.back() = bad;
        EXPECT_THROW((void)kernel.evaluate(bonds, weights, sites), std::invalid_argument);
        for (const auto& site : sites)
            ASSERT_EQ(site_bits(site), site_bits(sentinel));
    }

    bonds.back() = last;
    (void)kernel.evaluate(bonds, weights, sites);
    // At the grid corner, q = x^2 + y^2 + z^2 in units of (a/4)^2.
    // The 126 neighbours with 0 < q < 64 give rho = 4096 sum(q^-3).
    EXPECT_NEAR(sites.front().density, 14553.555691768040, 5e-10);
    // At r=a both dimer densities are one. The shift is eps/512, and the two
    // radial site derivatives coincide. The weight sum is 1, the difference -1/2.
    const double b = eps / a * (-4.5 + 3 * c);
    for (int i : {last.i, last.j})
    {
        EXPECT_EQ(sites[i].density, 1);
        EXPECT_NEAR(sites[i].energy, eps * (.5 * (1 - 1. / 512) - c), 1e-14);
        expect_vector(sites[i].force, {i == last.i ? b : -b, 0, 0});
        expect_vector(sites[i].current, {-.5 * b, 0, 0});
    }
    for (double distance : {2 * a, 3 * a})
    {
        bonds.back().delta = {distance, 0, 0};
        (void)kernel.evaluate(bonds, weights, sites);
        for (int i : {last.i, last.j})
            EXPECT_EQ(site_bits(sites[i]), site_bits(EAMSite{0, 0, {0, 0, 0}, {0, 0, 0}}));
    }

    // Even a list long enough for a team has at most one valid bond for two sites.
    WeightedEAM pair(copper, 2, 2 * a, 0);
    bonds.assign(bonds.size(), SiteBond{0, 1, {a, 0, 0}});
    std::array pair_sites{sentinel, sentinel};
    EXPECT_THROW((void)pair.evaluate(bonds, std::array{.25, .75}, pair_sites), std::invalid_argument);
    for (const auto& site : pair_sites)
        EXPECT_EQ(site_bits(site), site_bits(sentinel));
}

#ifdef _OPENMP
TEST(WeightedEAM, EvaluatePreservesAllBitsAcrossThreadCounts)
{
    const auto restore = use_fixed_team(1);
    WeightedEAM kernel(copper, site_count, 2 * a, a / 2);
    const auto bonds = dense_bonds();
    std::array<double, site_count> weights{};
    for (int i = 0; i < site_count; ++i)
        weights[i] = (i % 5) * .25;
    std::vector<EAMSite> reference(site_count);
    const auto serial = kernel.evaluate(bonds, weights, reference);
    // Same corner sum, multiplied termwise by 1 - 10t^3 + 15t^4 - 6t^5
    // with t = max(0, sqrt(q)/2 - 3) for the width a/2.
    EXPECT_NEAR(reference.front().density, 14553.134465627862, 5e-10);
    EXPECT_EQ(reference.back().density, 1);
    EXPECT_NEAR(reference.back().energy, eps * (.5 * (1 - 1. / 512) - c), 1e-14);
    for (int threads : {2, 4, 2})
    {
        SCOPED_TRACE(threads);
        omp_set_num_threads(threads);
        int observed = 0;
#pragma omp parallel
        {
#pragma omp single
            observed = omp_get_num_threads();
        }
        ASSERT_EQ(observed, threads);
        std::vector<EAMSite> sites(site_count, EAMSite{1, 2, {3, 4, 5}, {6, 7, 8}});
        const auto result = kernel.evaluate(bonds, weights, sites);
        EXPECT_EQ(std::bit_cast<std::uint64_t>(result.energy), std::bit_cast<std::uint64_t>(serial.energy));
        for (int k = 0; k < 6; ++k)
            EXPECT_EQ(std::bit_cast<std::uint64_t>(result.virial[k]), std::bit_cast<std::uint64_t>(serial.virial[k]));
        for (int i = 0; i < site_count; ++i)
            EXPECT_EQ(site_bits(sites[i]), site_bits(reference[i])) << i;
    }
}
#endif

TEST(WeightedEAM, ProjectedStiffnessPreservesSignedNodalBlocksInTheConstantRegion)
{
    // Cu dimer, x = r/a. Apart from a constant, U/eps = x^-9 - 2c x^-3.
    // At x = 1 the Cartesian curvatures are U''/a^2 and U'/a^2.
    const double axial = eps / (a * a) * (90 - 24 * c);
    const double transverse = eps / (a * a) * (-9 + 6 * c);
    const std::array diagonal{axial, transverse, transverse};
    const auto k = projected_stiffness(copper, dimer, std::array{-.5, 1., .75, .5}, 2, 2 * a, a / 2);
    ASSERT_EQ(k.size(), 36);
    constexpr std::array jump{1.25, -.5};
    for (int i = 0; i < 6; ++i)
    {
        for (int j = 0; j < 6; ++j)
            EXPECT_NEAR(k[6 * i + j], i % 3 == j % 3 ? jump[i / 3] * jump[j / 3] * diagonal[i % 3] : 0., 1e-13);
    }
}

TEST(WeightedEAM, ProjectedStiffnessDifferentiatesBothSwitchedTermsOnAnObliqueBond)
{
    // Sutton & Chen (1990), Pd. With x = r/3.89 and w = 10t^3 - 15t^4 + 6t^5 at t = 1 - 3x/4,
    // U = .004179 [w (x^-12 - (3/4)^12) - 2(108.27) sqrt(w x^-7)].
    // U''/3.89^2 and U'/3.89^2 at x = 1 include nonzero switch curvature.
    constexpr double axial = -.82025469067754848;
    constexpr double transverse = .14029971490879250;
    const EAMPotential palladium(molrs::Element::Pd, "sutton-chen");
    const Vec3 axis{1. / 3, 2. / 3, -2. / 3};
    const std::array sites{Vec3{0, 0, 0}, axis * 3.89};
    const double cutoff = 4 * 3.89 / 3;
    const auto k = projected_stiffness(palladium, sites, free_tip, 1, cutoff, cutoff);
    ASSERT_EQ(k.size(), 9);
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            EXPECT_NEAR(k[3 * i + j], (i == j ? transverse : 0.) + (axial - transverse) * axis[i] * axis[j], 1e-13);
    }
}

TEST(WeightedEAM, ProjectedStiffnessCouplesBothNeighborsThroughAClampedCenter)
{
    // The center sits between the tips in index order. For arm lengths ax, ay,
    // U/eps = x^-9 + y^-9 - c (x^-3 + y^-3 + sqrt(x^-6 + y^-6)) + const.
    // The mixed derivative at (1,1) comes entirely from the clamped site's embedding energy.
    const std::array sites{Vec3{a, 0, 0}, Vec3{0, 0, 0}, Vec3{0, a, 0}};
    const auto k = projected_stiffness(copper, sites, std::array{1., 0., 0., 0., 0., 1.}, 2, 1.25 * a, a / 8);
    ASSERT_EQ(k.size(), 36);
    const double mixed = eps / (a * a) * 4.5 * c / std::numbers::sqrt2;
    const double axial = eps / (a * a) * (90 - c * (12 + 16.5 / std::numbers::sqrt2));
    const double transverse = eps / (a * a) * (-9 + 3 * c * (1 + 1 / std::numbers::sqrt2));
    EXPECT_NEAR(k[0], axial, 1e-13);
    EXPECT_NEAR(k[7], transverse, 1e-13);
    EXPECT_NEAR(k[4], mixed, 1e-13);
    EXPECT_NEAR(k[24], mixed, 1e-13);
    EXPECT_EQ(k[3], 0);
}

TEST(WeightedEAM, ProjectedStiffnessResolvesBothSwitchEndpointsWithStableNeighbors)
{
    // Three collinear sites at -ax, 0, ax, cutoff 2a and width a. Define
    // p(x) = w(x)(x^-9 - 2^-9), g(x) = w(x)x^-6 with the quintic at t = clamp(2-x,0,1).
    // U/eps = 2p(x) + p(2x) - c [2 sqrt(g(x)+g(2x)) + sqrt(2g(x))].
    // Pin U''/a^2 and U'/(x a^2) on both sides of x=1 and at the two coincident switch events.
    constexpr double pins[][3] = {{15. / 16, -1.7890287684304692, .49568224165959792},
                                  {1., -1.3639394520874782, .36663798109186594},
                                  {17. / 16, -.91274159402300137, .27938965141499331}};
    for (const auto& [x, axial, transverse] : pins)
    {
        SCOPED_TRACE(x);
        const std::array sites{Vec3{-a * x, 0, 0}, Vec3{0, 0, 0}, Vec3{a * x, 0, 0}};
        const auto k = projected_stiffness(copper, sites, std::array{-1., 0., 1.}, 1, 2 * a, a);
        ASSERT_EQ(k.size(), 9);
        EXPECT_NEAR(k[0], axial, 1e-13);
        EXPECT_NEAR(k[4], transverse, 1e-13);
        EXPECT_NEAR(k[8], transverse, 1e-13);
    }
}

TEST(WeightedEAM, ProjectedStiffnessKeepsRigidTranslationsAndZeroMaps)
{
    for (double weight : {0., 1.})
    {
        EXPECT_EQ(projected_stiffness(copper, dimer, std::array{weight, weight}, 1, 6.5, 6.5 / 4096),
                  std::vector<double>(9, 0.));
    }
}

TEST(WeightedEAM, ProjectedStiffnessRejectsMismatchedOrOversizedMaps)
{
    EXPECT_THROW((void)projected_stiffness(copper, {}, {}, 1, 6.5, .65), std::invalid_argument);
    EXPECT_THROW((void)projected_stiffness(copper, dimer, {}, 0, 6.5, .65), std::invalid_argument);
    EXPECT_THROW((void)projected_stiffness(copper, dimer, free_tip, 2, 6.5, .65), std::invalid_argument);
    EXPECT_THROW((void)projected_stiffness(copper, dimer, std::vector<double>(514), 257, 6.5, .65),
                 std::invalid_argument);
    std::vector<Vec3> chain;
    chain.reserve(4097);
    for (int i = 0; i < 4097; ++i)
        chain.emplace_back(4. * i, 0, 0);
    EXPECT_THROW((void)projected_stiffness(copper, chain, std::vector<double>(4097), 1, 6.5, .65),
                 std::invalid_argument);
}

TEST(WeightedEAM, ProjectedStiffnessRejectsInvalidSwitchWindows)
{
    for (double width : {-1., 0., std::nextafter(6.5 / 4096, 0.), 7., infinity, nan_value})
        EXPECT_THROW((void)projected_stiffness(copper, dimer, free_tip, 1, 6.5, width), std::invalid_argument);
    for (double cutoff : {-1., 0., 1e-60, 1e200, infinity, nan_value})
        EXPECT_THROW((void)projected_stiffness(copper, dimer, free_tip, 1, cutoff, cutoff), std::invalid_argument);
}

TEST(WeightedEAM, ProjectedStiffnessRejectsIsolatedSitesEvenWhenClamped)
{
    const std::array sites{Vec3{0, 0, 0}, Vec3{4, 0, 0}, Vec3{10, 0, 0}};
    EXPECT_THROW((void)projected_stiffness(copper, sites, std::array{0., 1., 0.}, 1, 6., 1.), std::invalid_argument);
}

TEST(WeightedEAM, ProjectedStiffnessRejectsInvalidGeometryAndOverflow)
{
    // At 1e-29 Angstrom the Cu pair energy and force are finite but its second derivative overflows.
    for (double distance : {0., nan_value, infinity, 1e200, 1e-29})
    {
        const std::array sites{Vec3{0, 0, 0}, Vec3{0, distance, 0}};
        EXPECT_THROW((void)projected_stiffness(copper, sites, free_tip, 1, 6.5, .65), std::invalid_argument);
    }
    for (double weight : {nan_value, infinity, 1e200})
    {
        EXPECT_THROW((void)projected_stiffness(copper, dimer, std::array{0., weight}, 1, 6.5, .65),
                     std::invalid_argument);
    }
}

TEST(WeightedEAM, ProjectedStiffnessResolvesObliqueBondsWithinOneUlpOfTheSwitch)
{
    // Pd, Sutton & Chen (1990). Differentiate the total trimer energy twice along
    // y -> y + s (1, -1/2, 0) using the exact binary64 coordinates. The third
    // site keeps both densities positive even when the first bond reaches 5 A.
    const EAMPotential palladium(molrs::Element::Pd, "sutton-chen");
    const auto curvature = [&](const Vec3& tip, const Vec3& anchor, double width) {
        const std::array sites{Vec3{0, 0, 0}, tip, anchor};
        return projected_stiffness(palladium, sites, std::array{1., -.5, 0.}, 1, 5., width).at(4);
    };
    EXPECT_NEAR(curvature({2.997, 3.9960000000000004, 0}, {1.4985, 1.9980000000000002, 2.375}, .005),
                -.39261872817321530, 1e-12);
    const Vec3 anchor{1.5, 2., 2.375};
    EXPECT_NEAR(curvature({std::nextafter(3., 0.), 4., 0}, anchor, 5. / 4096), -.30648833941361259, 1e-12);
    EXPECT_NEAR(curvature({3., std::nextafter(4., 0.), 0}, anchor, 5. / 4096), -.30648855538989786, 1e-12);
}

TEST(WeightedEAM, CheckProjectedStepUsesEachMassForThreeRowsWithoutChangingInputs)
{
    // Independent signed columns with a clamped middle site. Each axis in turn
    // reaches dt^2 sum_j |K_ij| = 4 M_(i/3) at dt = 1, with all other rows below it.
    std::array weights{1., -.5, -0., 0., -1., -.5};
    std::array mass{1., 2.};
    const auto bits = [](const auto& v) { return std::bit_cast<std::array<std::byte, sizeof(v)>>(v); };
    const auto original_weights = bits(weights);
    const auto original_mass = bits(mass);
    for (std::size_t axis = 0; axis < 6; ++axis)
    {
        SCOPED_TRACE(axis);
        std::array<double, 36> k{};
        for (std::size_t i = 0; i < 6; ++i)
            k[7 * i] = i == axis ? 4 * mass[i / 3] : 1.;
        const auto original_k = bits(k);
        for (double step : {std::nextafter(1., 0.), 1.})
        {
            if (step < 1.)
            {
                EXPECT_NO_THROW(check_projected_step(weights, k, mass, step));
            }
            else
            {
                EXPECT_THROW(check_projected_step(weights, k, mass, step), std::invalid_argument);
            }
            EXPECT_EQ(bits(weights), original_weights);
            EXPECT_EQ(bits(mass), original_mass);
            EXPECT_EQ(bits(k), original_k);
        }
    }
}

TEST(WeightedEAM, CheckProjectedStepCountsNegativeOffDiagonalMagnitudes)
{
    // The leading block has eigenvalues 2 and 4. Diagonals alone give 3 and signed row sums give 2.
    const std::array k{3., -1., 0., -1., 3., 0., 0., 0., 1.};
    EXPECT_NO_THROW(check_projected_step(free_tip, k, unit_mass, std::nextafter(1., 0.)));
    EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, 1.), std::invalid_argument);
    EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, std::nextafter(1., 2.)), std::invalid_argument);
}

TEST(WeightedEAM, CheckProjectedStepResolvesSubUlpMargins)
{
    // The first row sums to (4 - 2^-51) + (2^-51 - 2^-104), then exactly 4.
    auto k = unit_matrix(3);
    k[0] = std::nextafter(4., 0.);
    k[1] = k[3] = std::nextafter(0x1p-51, 0.);
    EXPECT_NO_THROW(check_projected_step(free_tip, k, unit_mass, 1.));
    k[1] = k[3] = 0x1p-51;
    EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, 1.), std::invalid_argument);

    // With x = 2^-53 the product is 4(1 + 2x)(1 - x)^2 = 4(1 - 3x^2 + 2x^3).
    k[0] = std::nextafter(4., infinity);
    k[1] = k[3] = 0.;
    EXPECT_NO_THROW(check_projected_step(free_tip, k, unit_mass, std::nextafter(1., 0.)));
}

TEST(WeightedEAM, CheckProjectedStepAvoidsIntermediateStepOverflowAndUnderflow)
{
    // K = I/M gives dt^2 / M^2 = 1 or 4 even when binary64 cannot represent dt^2.
    for (double mass : {0x1p-600, 0x1p600})
    {
        const double d = 1 / mass;
        const std::array k{d, 0., 0., 0., d, 0., 0., 0., d};
        EXPECT_NO_THROW(check_projected_step(free_tip, k, std::array{mass}, mass));
        EXPECT_THROW(check_projected_step(free_tip, k, std::array{mass}, 2 * mass), std::invalid_argument);
    }
}

TEST(WeightedEAM, CheckProjectedStepResolvesTheStrictBoundAtBothExponentLimits)
{
    // K = M I gives the exact threshold dt = 2, even when 4 M overflows
    // or every nonzero matrix entry is the least subnormal.
    for (double mass : {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max()})
    {
        SCOPED_TRACE(mass);
        const std::array k{mass, 0., 0., 0., mass, 0., 0., 0., mass};
        EXPECT_NO_THROW(check_projected_step(free_tip, k, std::array{mass}, std::nextafter(2., 0.)));
        EXPECT_THROW(check_projected_step(free_tip, k, std::array{mass}, 2.), std::invalid_argument);
        EXPECT_THROW(check_projected_step(free_tip, k, std::array{mass}, std::nextafter(2., infinity)),
                     std::invalid_argument);
    }
}

TEST(WeightedEAM, CheckProjectedStepRetainsTheLastSubnormalInTheRowSum)
{
    // Subtract the predecessor of each remaining gap from 4. The first
    // row is strictly below the cap by one subnormal, then equal to it.
    const auto weights = unit_matrix(8);
    const std::vector<double> mass(8, 1.);
    auto k = unit_matrix(24);
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    double gap = 4.;
    std::size_t column = 0;
    while (gap > tiny)
    {
        ASSERT_LT(column, 23U);
        const double term = std::nextafter(gap, 0.);
        k[column] = k[column * 24] = term;
        gap -= term;
        ++column;
    }
    ASSERT_EQ(gap, tiny);
    EXPECT_NO_THROW(check_projected_step(weights, k, mass, 1.));
    k[column] = k[column * 24] = tiny;
    EXPECT_THROW(check_projected_step(weights, k, mass, 1.), std::invalid_argument);
}

TEST(WeightedEAM, CheckProjectedStepAcceptsIndependentlyScaledColumnsAndCoordinates)
{
    // Orthogonal columns. The leading block is D [[1,1/2],[1/2,1]] D
    // with D = diag(2^450,2^-450). The largest scaled row sum is 1 + 2^-901.
    const std::array weights{0x1p600, -0x1p-600, 0x1p600, 0x1p-600};
    auto k = unit_matrix(6);
    k[0] = 0x1p900;
    k[7] = 0x1p-900;
    k[1] = k[6] = .5;
    EXPECT_NO_THROW(check_projected_step(weights, k, std::array{1., 1.}, 0x1p-450));
}

TEST(WeightedEAM, CheckProjectedStepAcceptsResolvedNearlyDependentDirections)
{
    // The column correlation matrix and K have minimum eigenvalues
    // 1 - 1/sqrt(1 + 2^-28) and 2^-29, both greater than 1e-9.
    const std::array weights{1., 1., 0., 0x1p-14};
    auto k = unit_matrix(6);
    k[1] = k[6] = 1. - 0x1p-29;
    EXPECT_NO_THROW(check_projected_step(weights, k, std::array{1., 1.}, 1.));
}

TEST(WeightedEAM, CheckProjectedStepRejectsDependentColumnsEvenWithPositiveStiffness)
{
    const auto k = unit_matrix(6);
    const std::array mass{1., 1.};
    for (double scale : {0., 1., -2.})
    {
        const std::array weights{1., scale, -3., -3 * scale, 2., 2 * scale};
        EXPECT_THROW(check_projected_step(weights, k, mass, 1.), std::invalid_argument);
    }
    // Column three is the difference of the first two.
    const std::array dependent{1., 0., 1., 0., 1., -1., 1., 1., 0.};
    EXPECT_THROW(check_projected_step(dependent, unit_matrix(9), std::array{1., 1., 1.}, 1.), std::invalid_argument);
}

TEST(WeightedEAM, CheckProjectedStepRejectsAsymmetricSingularAndIndefiniteStiffness)
{
    auto k = unit_matrix(3);
    k[1] = 0x1p-80;
    EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, 1.), std::invalid_argument);
    // Even the largest row sum times dt^2 is below 4. The leading block
    // has eigenvalue 3 - b, nonpositive despite its positive diagonal.
    k[0] = k[4] = 3.;
    for (double b : {3., 4.})
    {
        k[1] = k[3] = b;
        EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, .5), std::invalid_argument);
    }
}

TEST(WeightedEAM, CheckProjectedStepRejectsInconsistentAndOversizedShapes)
{
    EXPECT_THROW(check_projected_step({}, {}, {}, 1.), std::invalid_argument);
    EXPECT_THROW(check_projected_step(free_tip, {}, unit_mass, 1.), std::invalid_argument);
    auto k = unit_matrix(3);
    EXPECT_THROW(check_projected_step(std::array{1.}, k, unit_mass, 1.), std::invalid_argument);
    EXPECT_THROW(check_projected_step(std::vector<double>(4097, 1.), k, unit_mass, 1.), std::invalid_argument);
    k.push_back(0.);
    EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, 1.), std::invalid_argument);
    const std::array ragged{1., 0., 0., 1., 0.};
    EXPECT_THROW(check_projected_step(ragged, unit_matrix(6), std::array{1., 1.}, 1.), std::invalid_argument);
    EXPECT_THROW(
        check_projected_step(unit_matrix(257), unit_matrix(std::size_t{3} * 257), std::vector<double>(257, 1.), 1.),
        std::invalid_argument);
}

TEST(WeightedEAM, CheckProjectedStepRejectsInvalidNumbers)
{
    const auto k = unit_matrix(3);
    for (double value : {nan_value, infinity})
    {
        EXPECT_THROW(check_projected_step(std::array{value, 1.}, k, unit_mass, 1.), std::invalid_argument);
        auto bad = k;
        bad.back() = value;
        EXPECT_THROW(check_projected_step(free_tip, bad, unit_mass, 1.), std::invalid_argument);
    }
    for (double value : {0., -1., nan_value, infinity})
    {
        EXPECT_THROW(check_projected_step(free_tip, k, std::array{value}, 1.), std::invalid_argument);
        EXPECT_THROW(check_projected_step(free_tip, k, unit_mass, value), std::invalid_argument);
    }
}

using ATV::cpu::multiscale::internal::check_projected_split;

TEST(WeightedEAM, CheckProjectedSplitEnforcesBothStrictStepBoundsWithoutChangingInputs)
{
    // The two maximal absolute row sums are 4 and 3. Only the first binds at dt = 1.
    std::array weights{-0., 1.};
    std::array mass{1.};
    std::array tight{3., -1., 0., -1., 3., -0., 0., -0., 2.};
    std::array loose{2., -1., 0., -1., 2., -0., 0., -0., 1.};
    const auto bits = [](const auto& v) { return std::bit_cast<std::array<std::byte, sizeof(v)>>(v); };
    const auto h0 = bits(weights);
    const auto m0 = bits(mass);
    const auto t0 = bits(tight);
    const auto l0 = bits(loose);
    const auto unchanged = [&] {
        EXPECT_EQ(bits(weights), h0);
        EXPECT_EQ(bits(mass), m0);
        EXPECT_EQ(bits(tight), t0);
        EXPECT_EQ(bits(loose), l0);
    };
    for (bool tight_first : {true, false})
    {
        SCOPED_TRACE(tight_first);
        const auto& k = tight_first ? tight : loose;
        const auto& s = tight_first ? loose : tight;
        EXPECT_NO_THROW(check_projected_split(weights, k, s, mass, std::nextafter(1., 0.)));
        unchanged();
        EXPECT_THROW(check_projected_split(weights, k, s, mass, 1.), std::invalid_argument);
        unchanged();
        EXPECT_THROW(check_projected_split(weights, k, s, mass, std::nextafter(1., 2.)), std::invalid_argument);
        unchanged();
    }
}

TEST(WeightedEAM, CheckProjectedSplitScalesTheTraceAtBothExponentLimits)
{
    // For K = S = M I, the shifted diagonal is M (1 - 3 eta), even if 3 M overflows.
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    for (double mass : {tiny, std::numeric_limits<double>::max()})
    {
        const std::array k{mass, 0., 0., 0., mass, 0., 0., 0., mass};
        EXPECT_NO_THROW(check_projected_split(free_tip, k, k, std::array{mass}, 1.));
    }
    // Here tr K < tr S, so the scale is tr S = 3 despite K's tiny third axis.
    auto k = unit_matrix(3);
    k[8] = tiny;
    EXPECT_NO_THROW(check_projected_split(free_tip, k, unit_matrix(3), unit_mass, 1.));
}

TEST(WeightedEAM, CheckProjectedSplitRejectsResidualTransverseStiffnessAfterCancellation)
{
    // Removing the isotropic preload I from diag(2,1,1) leaves two transverse zeros.
    // A one-ulp residual on every axis passes both isolated diagonal scalings.
    const std::array k{2., 0., 0., 0., 1., 0., 0., 0., 1.};
    const double u = std::numeric_limits<double>::epsilon();
    std::array s{1. + u, 0., 0., 0., u, 0., 0., 0., u};
    const auto original = s;
    EXPECT_NO_THROW(check_projected_step(free_tip, k, unit_mass, 1.));
    EXPECT_NO_THROW(check_projected_step(free_tip, s, unit_mass, 1.));
    EXPECT_THROW(check_projected_split(free_tip, k, s, unit_mass, 1.), std::invalid_argument);
    EXPECT_EQ(s, original);
}

TEST(WeightedEAM, CheckProjectedSplitUsesTheFullNodalTraceOnceForObliqueModes)
{
    // S has eigenvalue delta along (1,1,0). With K = S + I the trace scale is 6 + |3| = 9.
    constexpr double eta = 64 * 3 * std::numeric_limits<double>::epsilon();
    for (double delta : {8 * eta, 9.5 * eta})
    {
        const double b = delta - 1;
        const std::array s{1., b, 0., b, 1., 0., 0., 0., 1.};
        const std::array k{2., b, 0., b, 2., 0., 0., 0., 2.};
        if (delta < 9 * eta)
        {
            EXPECT_THROW(check_projected_split(free_tip, k, s, unit_mass, 1.), std::invalid_argument);
        }
        else
        {
            EXPECT_NO_THROW(check_projected_split(free_tip, k, s, unit_mass, 1.));
        }
    }
}

TEST(WeightedEAM, CheckProjectedSplitSeparatesSoftNodesFromSoftAxes)
{
    // Scale the second column of H by q, its mass and both stiffness blocks by q^2.
    // Within that node the weak-axis threshold is eta * (2 + delta), eta = 6 * 2^-46.
    for (double q : {0x1p-450, 1., 0x1p450})
    {
        SCOPED_TRACE(q);
        const std::array weights{1., 0., 0., q};
        const std::array mass{1., q * q};
        auto k = unit_matrix(6);
        k[21] = k[28] = mass[1];
        k[35] = mass[1] * 0x1p-40;
        EXPECT_NO_THROW(check_projected_split(weights, k, k, mass, 1.));
        k[35] = mass[1] * 0x1p-45;
        EXPECT_THROW(check_projected_split(weights, k, k, mass, 1.), std::invalid_argument);
    }
}

TEST(WeightedEAM, CheckProjectedSplitRequiresFullRankAndTwoValidOperators)
{
    const auto k = unit_matrix(3);
    const std::array dependent{1., -2., 2., -4.};
    const auto pair = unit_matrix(6);
    EXPECT_THROW(check_projected_split(dependent, pair, pair, std::array{1., 1.}, 1.), std::invalid_argument);
    EXPECT_THROW(check_projected_split(free_tip, k, k, std::array{0.}, 1.), std::invalid_argument);
    EXPECT_THROW(check_projected_split(free_tip, k, k, unit_mass, infinity), std::invalid_argument);

    const auto reject = [&](const auto& bad) {
        EXPECT_THROW(check_projected_split(free_tip, bad, k, unit_mass, .5), std::invalid_argument);
        EXPECT_THROW(check_projected_split(free_tip, k, bad, unit_mass, .5), std::invalid_argument);
    };
    auto bad = k;
    bad[1] = bad[3] = 2.; // eigenvalue -1, although all diagonals are positive
    reject(bad);
    bad[1] = .5;
    bad[3] = std::nextafter(.5, 0.);
    reject(bad);
    bad[1] = bad[3] = nan_value;
    reject(bad);
    reject(pair);
}

TEST(WeightedEAM, CheckProjectedSplitRejectsExactEqualityAfterTheObliqueShift)
{
    // The trace is exactly one. After the shift, (1,-1,0) has eigenvalue limit - b.
    constexpr double eta = 3 * 0x1p-46;
    constexpr double limit = 0x1p-12;
    constexpr double x = eta + limit;
    for (double b : {std::nextafter(limit, 0.), limit, std::nextafter(limit, 1.)})
    {
        const std::array k{x, b, 0., b, x, 0., 0., 0., 1 - 2 * x};
        if (b < limit)
        {
            EXPECT_NO_THROW(check_projected_split(free_tip, k, k, unit_mass, .25));
        }
        else
        {
            EXPECT_THROW(check_projected_split(free_tip, k, k, unit_mass, .25), std::invalid_argument);
        }
    }
}

TEST(WeightedEAM, CheckProjectedSplitRetainsTheTraceTailAcrossDiagonalCancellation)
{
    // With t = q^2 the trace is 2 + t. At b = q(1 - 3 eta/2) the shifted leading
    // determinant is -t (eta^2/4 + eta t (1 - eta)). One ulp below b it is positive.
    constexpr double eta = 3 * 0x1p-46;
    for (double q : {0x1p-31, 0x1p-40})
    {
        SCOPED_TRACE(q);
        const double b = q * (1 - 1.5 * eta);
        std::array k{2 * eta + q * q, b, 0., b, 1., 0., 0., 0., 1 - 2 * eta};
        EXPECT_THROW(check_projected_split(free_tip, k, k, unit_mass, .25), std::invalid_argument);
        k[1] = k[3] = std::nextafter(b, 0.);
        EXPECT_NO_THROW(check_projected_split(free_tip, k, k, unit_mass, .25));
    }
}

TEST(WeightedEAM, CheckProjectedSplitRejectsAShiftedThreeAxisMechanismInEitherOrder)
{
    // K = S has unit trace. After shifting, (1,1,0) decouples in xyz order.
    // On its orthogonal plane the determinant is 2^-22 * 1/2 - 2 t^2.
    constexpr double eta = 3 * 0x1p-46;
    constexpr double limit = 0x1p-12;
    constexpr double x = .25 - eta / 2;
    constexpr double b = .25 - 1.5 * eta - 0x1p-22;
    constexpr double z = .5 + eta;
    constexpr std::array weights{1., -0.};
    for (double t : {limit / 2, limit, std::nextafter(limit, 1.)})
    {
        SCOPED_TRACE(t);
        for (const auto& k : {std::array{x, b, t, b, x, -t, t, -t, z}, std::array{x, t, b, t, z, -t, b, -t, x}})
        {
            SCOPED_TRACE(k[1]);
            EXPECT_NO_THROW(check_projected_step(weights, k, unit_mass, 1.));
            if (t < limit)
            {
                EXPECT_NO_THROW(check_projected_split(weights, k, k, unit_mass, 1.));
            }
            else
            {
                EXPECT_THROW(check_projected_split(weights, k, k, unit_mass, 1.), std::invalid_argument);
            }
        }
    }
}
