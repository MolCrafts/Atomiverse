/// @file tests/cpu/planewave/internal/test_occupied_overlap.cpp
/// @brief Unit tests of cpu/planewave/internal/occupied_overlap.h.

#include "atomiverse/cpu/planewave/internal/occupied_overlap.h"

#include <stdexcept>

#include <gtest/gtest.h>

using namespace ATV::cpu::pw::internal;
using Cx = std::complex<ATV::AccReal>;

namespace {
/// Modes (h, 0, 0) in the given order.
GVectorList sphere(std::initializer_list<int> h) {
    GVectorList out;
    for (const int i : h) {
        out.h.push_back(i);
        out.k.push_back(0);
        out.l.push_back(0);
        out.g.push_back({});
    }
    return out;
}
} // namespace

TEST(OccupiedOverlap, MatchesShiftedModesInAnyOrder) {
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

TEST(OccupiedOverlap, ModesOutsideKetSphereVanish) {
    const auto m = occupied_overlap(sphere({0, 1}), {1, 1}, sphere({0, 1}),
                                    {1, 1}, 1, {3, 0, 0});
    EXPECT_EQ(m(0, 0), 0.0);
}

TEST(OccupiedOverlap, RejectsWrongCoefficientCount) {
    EXPECT_THROW(occupied_overlap(sphere({0, 1}), {1}, sphere({0}), {1}, 1, {}),
                 std::invalid_argument);
    EXPECT_THROW(occupied_overlap(sphere({0}), {}, sphere({0}), {}, 0, {}),
                 std::invalid_argument);
}
