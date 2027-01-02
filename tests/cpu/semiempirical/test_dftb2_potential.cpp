/// @file tests/cpu/semiempirical/test_dftb2_potential.cpp
#include "../../../src/cpu/semiempirical/dftb2_potential.h"

#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using ATV::cpu::semiempirical::internal::dftb2::electrostatic_potential;
using Coordinates = std::array<std::vector<ATV::StorageReal>, 3>;
using Point = std::array<double, 3>;

// DFTB+ 26.1, mio-1-1, 0 K singlets, atomic SCC to 1e-11 e, H=s, O/N=p.
// Cartesian coordinates below in Å, passed to dftbp_set_coords and
// dftbp_get_elstat_potential in Bohr (1 Å = 1.8897261245650618 Bohr).
// After dftbp_get_energy, use dftbp_get_gross_charges [e] from the same
// solve to isolate the query. The closest point resolves the short-range
// softening at the required absolute tolerance of 1e-6 Hartree/e.
constexpr std::array points{Point{.2, -.4, 2.}, Point{-1., .3, -1.5}, Point{3., 1., -.5},
                            Point{0., 0., .1},  Point{0., 0., 30.},   Point{0., 0., .001}};

TEST(Dftb2Potential, ElectrostaticPotentialMatchesWater)
{
    // O, H, H. Net charge 0 e.
    const Coordinates water{{{0., .757, -.742}, {0., 0., .062}, {0., .586, .612}}};
    constexpr std::array charges{-.5874493564507552, .2943597307457251, .2930896257050295};
    constexpr std::array reference{-.0365732100476273, .04088451351142715,     .00045768452046301977,
                                   2.7638548310651596, -.00020765896284116216, 310.5409257470733};
    const auto result = electrostatic_potential(water, charges, points);
    ASSERT_EQ(result.size(), reference.size());
    for (std::size_t i = 0; i < reference.size(); ++i)
        EXPECT_NEAR(result[i], reference[i], 1e-6) << i;
}

TEST(Dftb2Potential, ElectrostaticPotentialMatchesAmmonium)
{
    // N, H, H, H, H. Net charge +1 e.
    const Coordinates ammonium{{{0., .62, .58, -.56, -.61}, {0., .59, -.64, .62, -.58}, {0., .58, -.57, -.63, .59}}};
    constexpr std::array charges{-.051634222911555616, .26279441759675504, .26112825301112963, .2646821065099052,
                                 .26302944579376475};
    constexpr std::array reference{-.2507227011055797, -.30153968096799233,  -.1644253911737915,
                                   -.2640497439815932, -.017634352047297956, 26.78634500232612};
    const auto result = electrostatic_potential(ammonium, charges, points);
    ASSERT_EQ(result.size(), reference.size());
    for (std::size_t i = 0; i < reference.size(); ++i)
        EXPECT_NEAR(result[i], reference[i], 1e-6) << i;
}

TEST(Dftb2Potential, ElectrostaticPotentialRejectsUnsupportedPoints)
{
    const Coordinates origin{{{0.}, {0.}, {0.}}};
    constexpr std::array charges{1.};
    EXPECT_THROW(electrostatic_potential(origin, charges, {}), std::invalid_argument);
    for (double x : {0., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::max()})
    {
        const std::array invalid{Point{1., 0., 0.}, Point{x, 0., 0.}};
        EXPECT_THROW(electrostatic_potential(origin, charges, invalid), std::invalid_argument);
    }
}
} // namespace
