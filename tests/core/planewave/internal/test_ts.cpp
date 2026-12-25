#include "atomiverse/core/planewave/internal/ts.h"
#include <gtest/gtest.h>

namespace ts = ATV::pw::internal::ts;
namespace d2 = ATV::pw::internal::d2;

TEST(Ts, ElementRejectsUntabulatedSpecies) {
    EXPECT_THROW(ts::element(19), std::invalid_argument);
}

TEST(Ts, MixedC6RespectsExchangeSymmetry) {
    const auto si = ts::element(14), o = ts::element(8);
    EXPECT_DOUBLE_EQ(ts::mixed_c6(si, si), 305);
    EXPECT_DOUBLE_EQ(ts::mixed_c6(o, si), ts::mixed_c6(si, o));
}

TEST(Ts, VolumeDerivativeIncludesDampingRadius) {
    const double r2 = 49;
    auto pair = [&](double v) {
        return d2::pair({305 * v, 0.94 * 4.2 * (1 + std::cbrt(v))}, r2);
    };
    constexpr double h = 1e-5;
    EXPECT_NEAR(ts::volume_derivative(pair(1), r2, 0.5, 1),
                (pair(1 + h).energy - pair(1 - h).energy) / (2 * h), 1e-11);
}
