/// @file tests/cpu/planewave/internal/test_occupied_overlap.cpp
/// @brief Unit tests of cpu/planewave/internal/occupied_overlap.h.

#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"

#include <array>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

using namespace ATV::cpu::pw::internal;
using Cx = std::complex<ATV::AccReal>;

namespace
{
/// Modes (h, 0, 0) in the given order.
GVectorList sphere(std::initializer_list<int> h)
{
    GVectorList out;
    for (const int i : h)
    {
        out.h.push_back(i);
        out.k.push_back(0);
        out.l.push_back(0);
        out.g.emplace_back();
    }
    return out;
}
} // namespace

TEST(OccupiedOverlap, MatchesShiftedModesInAnyOrder)
{
    const auto bra = sphere({0, 1, -1});
    const auto ket = sphere({2, 0, 1});
    // Two bands. The shift by one pairs bra 0→ket 1, 1→2, −1→0.
    const std::vector<Cx> c{{1, 1}, 2, 3, 0, {0, 1}, 1};
    const std::vector<Cx> d{5, 7, 11, 1, 0, 2};
    const auto m = occupied_overlap(bra, c, ket, d, 2, {1, 0, 0});
    using C = std::complex<double>;
    EXPECT_EQ(m(0, 0), C(1, -1) * 11. + 2. * 5. + 3. * 7.);
    EXPECT_EQ(m(0, 1), C(1, -1) * 2. + 2. * 1.);
    EXPECT_EQ(m(1, 0), C(0, -1) * 5. + 7.);
    EXPECT_EQ(m(1, 1), C(0, -1));
}

TEST(OccupiedOverlap, ModesOutsideKetSphereVanish)
{
    const std::array<Cx, 2> c{1, 1};
    const auto m = occupied_overlap(sphere({0, 1}), c, sphere({0, 1}), c, 1, {3, 0, 0});
    EXPECT_EQ(m(0, 0), 0.0);
}

TEST(OccupiedOverlap, UsesOnlyOccupiedRowsOfUnequalSpheres)
{
    const std::array<Cx, 3> bra{Cx{1, 2}, Cx{2, -1}, 7};
    const std::array<Cx, 4> ket{Cx{3, 1}, Cx{1, -1}, 99, 99};
    // Shift +1 pairs -1 with 0 and 0 with 1. The last bra mode has no
    // partner. The two 99s are the empty band in the solver workspace.
    const auto m = occupied_overlap(sphere({-1, 0, 1}), bra, sphere({1, 0}), std::span(ket).first(2), 1, {1, 0, 0});
    // (1 - 2i)(1 - i) + (2 + i)(3 + i) = 4 + 2i.
    EXPECT_EQ(m(0, 0), Cx(4, 2));
    EXPECT_THROW(occupied_overlap(sphere({-1, 0, 1}), bra, sphere({1, 0}), ket, 1, {1, 0, 0}), std::invalid_argument);
}

TEST(OccupiedOverlap, RejectsWrongCoefficientCount)
{
    const std::array<Cx, 1> c{1};
    EXPECT_THROW(occupied_overlap(sphere({0, 1}), c, sphere({0}), c, 1, {}), std::invalid_argument);
    EXPECT_THROW(occupied_overlap(sphere({0}), {}, sphere({0}), {}, 0, {}), std::invalid_argument);
}
