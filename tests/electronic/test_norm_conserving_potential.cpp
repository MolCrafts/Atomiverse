/// @file tests/electronic/test_norm_conserving_potential.cpp
/// @brief Unit tests of electronic/norm_conserving_potential.h: the
///        argument guards of the non-virtual
///        `NormConservingPotential::local_r`. The concrete provider
///        (`cpu::pw::GthPseudopotential`) is only a vehicle.

#include <array>
#include <span>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/norm_conserving_potential.h"

using namespace ATV;

TEST(NormConservingPotential, LocalRRejectsInvalidShapesBeforeWritingOutput) {
    cpu::pw::GthPseudopotential potential(molrs::Element::H, "GTH-PBE-q1");
    const std::array<AccReal, 2> r{0, -1};
    std::array<AccReal, 2> v{9, 9}, dv{8, 8};
    EXPECT_THROW(potential.local_r(r, v, dv), std::invalid_argument);
    EXPECT_EQ(v[0], 9);
    EXPECT_EQ(dv[1], 8);
    const std::array<AccReal, 1> valid{0};
    EXPECT_THROW(potential.local_r(valid, v, dv), std::invalid_argument);
    EXPECT_EQ(v[1], 9);
    EXPECT_EQ(dv[0], 8);
    std::array<AccReal, 3> storage{0, 1, 2};
    const auto before = storage;
    EXPECT_THROW(potential.local_r(std::span(storage).first(2),
                                   std::span(storage).subspan(1), dv),
                 std::invalid_argument);
    EXPECT_EQ(storage, before);
    const std::array<AccReal, 2> disjoint{0, 1};
    EXPECT_THROW(potential.local_r(disjoint, v, v), std::invalid_argument);
    EXPECT_EQ(v[0], 9);
}
