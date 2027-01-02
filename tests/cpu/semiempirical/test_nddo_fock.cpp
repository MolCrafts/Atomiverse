/// @file tests/cpu/semiempirical/test_nddo_fock.cpp
/// @brief Unit tests of `NDDOFockBuilder` (cpu/semiempirical/nddo_fock.h): the
///        cached two-center build reproduces the direct build, and the cache
///        lifecycle (`cache_two_center`, `has_two_center_cache`,
///        `release_two_center`).
#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include "atomiverse/cpu/semiempirical/nddo_fock.h"
#include "atomiverse/semiempirical/nddo_parameters.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

TEST(NDDOFockBuilder, BuildCachedMatchesDirectBuild)
{
    // Formaldehyde plus a distant water: s/p and s-only blocks of every size.
    cpu::Frame frame(7);
    const int z[7] = {6, 8, 1, 1, 8, 1, 1};
    const double xyz[7][3] = {{0, 0, 0}, {0, 0, 1.21}, {0.94, 0, -0.54}, {-0.94, 0, -0.54},
                              {3, 0, 0}, {3.96, 0, 0}, {2.76, 0.93, 0}};
    for (int a = 0; a < 7; ++a)
    {
        frame.span(kAtom_atomic_number)[a] = z[a];
        frame.span(kAtom_x)[a] = xyz[a][0];
        frame.span(kAtom_y)[a] = xyz[a][1];
        frame.span(kAtom_z)[a] = xyz[a][2];
    }
    const NDDOSystem system{frame, 0, 1};
    const auto packed = static_cast<std::size_t>(system.n_orbitals) * (system.n_orbitals + 1) / 2;
    std::vector<double> hcore(packed);
    std::vector<double> density(packed);
    std::vector<double> spin(packed);
    for (std::size_t k = 0; k < packed; ++k)
    {
        hcore[k] = -1.0 + 0.01 * static_cast<double>(k % 17);
        density[k] = 0.3 * std::sin(0.7 * static_cast<double>(k));
        spin[k] = 0.5 * density[k];
    }
    NDDOFockBuilder direct;
    NDDOFockBuilder cached;
    const auto expected = direct.build(system, frame, hcore, density, spin);
    EXPECT_FALSE(cached.has_two_center_cache(system));
    EXPECT_THROW(cached.build_cached(system, hcore, density, spin), std::logic_error);
    ASSERT_TRUE(cached.cache_two_center(system, frame.span(kAtom_x), frame.span(kAtom_y), frame.span(kAtom_z)));
    ASSERT_TRUE(cached.has_two_center_cache(system));
    const auto fock = cached.build_cached(system, hcore, density, spin);
    ASSERT_EQ(fock.size(), expected.size());
    for (std::size_t k = 0; k < fock.size(); ++k)
        EXPECT_NEAR(fock[k], expected[k], 1e-12 * (1.0 + std::abs(expected[k])));
    cached.release_two_center();
    EXPECT_FALSE(cached.has_two_center_cache(system));
}

TEST(NDDOFockBuilder, BuildCachedRetainsNeighborsForStandalonePair)
{
    // Standalone integral callers supply the atom layout and raw coordinates.
    // The cache must keep the molecular rows it registers for those coordinates.
    NDDOSystem pair;
    const auto* h = ATV::semiempirical::nddo_parameter(pair.method, 1);
    ASSERT_NE(h, nullptr);
    pair.atoms = {{1, 0, 0, 1, 1., h}, {1, 1, 1, 1, 1., h}};
    pair.n_orbitals = pair.n_electrons = 2;
    pair.n_alpha = pair.n_beta = 1;
    const StorageReal yz[] = {0, 0};
    const std::vector<double> core(3);
    const std::vector<double> density{1., 1., 1.};
    const std::vector<double> spin{.5, .5, .5};
    NDDOFockBuilder cached;
    for (const double distance : {0.74, 1.1})
    {
        const StorageReal x[] = {0, static_cast<StorageReal>(distance)};
        const auto direct = NDDOFockBuilder{}.build(pair, x, yz, yz, core, density, spin);
        EXPECT_THROW(cached.build_cached(pair, core, density, spin), std::logic_error);
        ASSERT_TRUE(cached.cache_two_center(pair, x, yz, yz));
        ASSERT_TRUE(cached.has_two_center_cache(pair));
        EXPECT_EQ(cached.build_cached(pair, core, density, spin), direct);
        cached.release_two_center();
        EXPECT_FALSE(cached.has_two_center_cache(pair));
    }
}

TEST(NDDOFockBuilder, BuildSpinExchangeAveragesToRestrictedFock)
{
    cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = i * 0.9;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    const NDDOSystem system{frame, 1, 2};
    const std::vector<double> total{0.5, 0.5, 0.5};
    const std::vector<double> zero(3);
    NDDOFockBuilder builder;
    const auto alpha = builder.build(system, frame, zero, total, total);
    const auto beta = builder.build(system, frame, zero, total, zero);
    const auto restricted = builder.build(system, frame, zero, total, {0.25, 0.25, 0.25});
    EXPECT_NE(alpha[0], beta[0]);
    EXPECT_NE(alpha[1], beta[1]);
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(0.5 * (alpha[i] + beta[i]), restricted[i], 1e-13);
}
