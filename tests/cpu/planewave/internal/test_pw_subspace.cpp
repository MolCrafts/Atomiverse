/// @file tests/cpu/planewave/internal/test_pw_subspace.cpp
/// @brief Unit tests of cpu/planewave/internal/pw_subspace.h.
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

using namespace ATV::cpu::pw::internal;

TEST(PwSubspace, ComputeYlmGivesNormalizedCubicHarmonicsThroughF) {
    // Explicit Y_3m(q̂) in the m = −3..3 order (no Condon–Shortley sign).
    constexpr double pi = atv_test::planewave::kPi;
    const double x = .3, y = -.4, z = 1.2;
    const double r = std::sqrt(x * x + y * y + z * z);
    const double u = x / r, v = y / r, w = z / r;
    const std::array<double, 7> want{
        std::sqrt(35 / (32 * pi)) * v * (3 * u * u - v * v),
        std::sqrt(105 / (4 * pi)) * u * v * w,
        std::sqrt(21 / (32 * pi)) * v * (5 * w * w - 1),
        std::sqrt(7 / (16 * pi)) * w * (5 * w * w - 3),
        std::sqrt(21 / (32 * pi)) * u * (5 * w * w - 1),
        std::sqrt(105 / (16 * pi)) * w * (u * u - v * v),
        std::sqrt(35 / (32 * pi)) * u * (u * u - 3 * v * v)};
    std::array<double, 7> got{};
    compute_ylm(x, y, z, r, 3, got.data());
    for (int m = 0; m < 7; ++m)
        EXPECT_NEAR(got[m], want[m], 1e-15) << "m=" << m;
    EXPECT_THROW(compute_ylm(x, y, z, r, 4, got.data()), std::invalid_argument);
}

TEST(PwSubspace, InitSubspaceCompletesReflectedKineticPairs) {
    GVectorList modes{};
    modes.g.resize(7);
    modes.ekin = {0, 1, 1, 2, 2, 3, 3};
    const std::array partner{0, 2, 1, 4, 3, 6, 5};
    using Complex = std::complex<ATV::AccReal>;
    std::vector<Complex> basis;
    // Four lowest modes split the second pair. Both directions must survive.
    ASSERT_EQ(init_subspace(modes, {}, {}, {}, 1, basis, nullptr, partner), 5);
    for (int a = 0; a < 5; ++a) {
        const auto* v = basis.data() + 7 * a;
        for (int i = 0; i < 7; ++i)
            EXPECT_EQ(v[i], std::conj(v[partner[i]]));
        for (int b = 0; b < 5; ++b) {
            Complex overlap{};
            for (int i = 0; i < 7; ++i)
                overlap += std::conj(v[i]) * basis[7 * b + i];
            EXPECT_LT(std::abs(overlap - Complex(a == b)), 1e-14);
        }
    }
}
