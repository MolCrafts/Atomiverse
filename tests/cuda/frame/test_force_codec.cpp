/// @file tests/cuda/frame/test_force_codec.cpp
/// @brief Host arithmetic of the fixed-point force representation.
#include "atomiverse/cuda/frame/force_codec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace {
using namespace ATV::cuda;

template <typename Word>
concept Encodable = requires(Word word) { encode_force(1.0, word); };

template <typename Word>
concept Decodable = requires(Word word) { decode_force<double>(word); };

static_assert(Encodable<ForceWords> && Decodable<ForceWords>);
static_assert(Encodable<long long> && Decodable<long long>);
static_assert(!Encodable<int> && !Decodable<int>);

TEST(ForceCodec, DecodeForceByScalePreservesUnitForceExactly) {
    ForceWords word{};
    ASSERT_TRUE(encode_force(1.0, word));
    EXPECT_EQ((decode_force<double, true>(word)), 1.0);
}

TEST(ForceCodec, EncodeForcePreservesSignedSubTickRemainders) {
    for (double x : {0., -1e-15, 1e-15, 0.25 * kForceFixedResolution,
                     -0.25 * kForceFixedResolution, -1.3262031161120555e-5,
                     1.3262031161120555e-5}) {
        ForceWords word{};
        ASSERT_TRUE(encode_force(x, word));
        EXPECT_LT(std::abs(word.residual), kResidualScale);
        EXPECT_EQ(word.coarse, static_cast<long long>(x * kForceFixedScale));
        if (x != 0.)
            EXPECT_NEAR(decode_force<double>(word), x, 1e-9 * std::abs(x));
        EXPECT_NEAR(decode_force<double>(word), x,
                    kForceFixedResolution / kResidualScale
                        + std::abs(x) * std::numeric_limits<double>::epsilon());
    }
}

TEST(ForceCodec, EncodeForceResolvesDiffuseForces) {
    for (double x : {-1.e-15, 1.e-15}) {
        ForceWords word{};
        ASSERT_TRUE(encode_force(x, word));
        EXPECT_NEAR(decode_force<double>(word), x, 1.e-9 * std::abs(x));
    }
}

TEST(ForceCodec, EncodeForceRejectsNonfiniteAndBoundaryValues) {
    const double limit = kFixedLimit / kForceFixedScale;
    ForceWords word{};
    for (double sign : {-1., 1.}) {
        EXPECT_TRUE(encode_force(sign * std::nextafter(limit, 0.), word));
        EXPECT_FALSE(
            encode_force(sign * std::nextafter(limit, INFINITY), word));
        EXPECT_FALSE(
            encode_force(sign * std::numeric_limits<double>::infinity(), word));
    }
    EXPECT_FALSE(encode_force(std::nan(""), word));
}

TEST(ForceCodec, SumFixedPreservesCancellationInEveryOrder) {
    std::array<double, 3> values{-0.04185794752139746, 0.00021663280812055216,
                                 0.04153052211364241};
    // Opposite signs and magnitudes within a factor of two make each
    // subtraction exact (Sterbenz). This is the sum of the three inputs.
    const double exact = (values[0] + values[2]) + values[1];
    ForceWords expected{};
    bool first = true;
    do {
        ForceWords total{};
        for (double value : values) {
            ForceWords word{};
            ASSERT_TRUE(encode_force(value, word));
            ASSERT_TRUE(force_codec::sum_fixed(total, word, total));
        }
        if (first) {
            expected = total;
            first = false;
        }
        EXPECT_EQ(total, expected);
        EXPECT_NEAR(decode_force<double>(total), exact, 1e-18);
    } while (std::next_permutation(values.begin(), values.end()));
}

TEST(ForceCodec, SumFixedAccumulatesLargeOpposingForces) {
    ForceWords positive{}, negative{}, total{};
    ASSERT_TRUE(encode_force(1200001., positive));
    ASSERT_TRUE(encode_force(-1200000., negative));
    // Both scaled products round down. After the whole-tick carry,
    // their exact positive fractions are 431/2048 and 15/16.
    EXPECT_EQ(positive.coarse, 4972820296173237672LL);
    EXPECT_EQ(positive.residual, 431 * kResidualScale / 2048);
    EXPECT_EQ(negative.coarse, -4972816152159777540LL);
    EXPECT_EQ(negative.residual, 15 * kResidualScale / 16);
    // Without carrying, each pair leaves 677 whole ticks in the residual.
    for (int i = 0; i < 50000; ++i) {
        ASSERT_TRUE(force_codec::sum_fixed(total, positive, total));
        ASSERT_TRUE(force_codec::sum_fixed(total, negative, total));
    }
    EXPECT_DOUBLE_EQ(decode_force<double>(total), 50000.);
}

TEST(ForceCodec, SumFixedRejectsLimbWrapAndOutOfRangeCarries) {
    long long single;
    EXPECT_FALSE(force_codec::sum_fixed(LLONG_MIN + 1, -1, single));
    EXPECT_TRUE(force_codec::sum_fixed(LLONG_MIN + 2, -1, single));
    EXPECT_TRUE(force_codec::sum_fixed(LLONG_MAX - 1, 1, single));
    ForceWords sum{};
    EXPECT_FALSE(force_codec::sum_fixed({LLONG_MAX, LLONG_MAX}, {1, 1}, sum));
    EXPECT_FALSE(force_codec::sum_fixed({LLONG_MIN, LLONG_MIN}, {-1, -1}, sum));
    EXPECT_FALSE(force_codec::sum_fixed({LLONG_MAX, 0}, {1, 0}, sum));
    EXPECT_FALSE(force_codec::sum_fixed({LLONG_MIN, 0}, {-1, 0}, sum));
    EXPECT_FALSE(force_codec::sum_fixed({0, LLONG_MAX}, {0, 1}, sum));
    EXPECT_FALSE(force_codec::sum_fixed({0, LLONG_MIN}, {0, -1}, sum));
    EXPECT_FALSE(
        force_codec::sum_fixed({LLONG_MAX, 0}, {0, kResidualScale}, sum));
    EXPECT_FALSE(
        force_codec::sum_fixed({LLONG_MIN + 1, 0}, {0, -kResidualScale}, sum));
    EXPECT_TRUE(
        force_codec::sum_fixed({LLONG_MAX, 0}, {0, kResidualScale - 1}, sum));
    EXPECT_TRUE(force_codec::sum_fixed({LLONG_MIN + 1, 0},
                                       {0, 1 - kResidualScale}, sum));
}

TEST(ForceCodec, DecodeForceCancelsIntegerCarryBeforeConversion) {
    // Cancel at bit 62 of the residual word, retaining just its low bit.
    constexpr long long ticks = (1LL << 62) / kResidualScale;
    const ForceWords word{ticks, 1 - ticks * kResidualScale};
    EXPECT_EQ(decode_force<double>(word),
              kForceFixedResolution / kResidualScale);
}
} // namespace
