/// @file extended_precision.h
/// @brief Gate the tests whose inputs only an extended long double can represent.
#pragma once

#include <gtest/gtest.h>

#include <limits>

/// Skip a test whose exact answer needs more range and precision than double.
/// On arm64 macOS long double is double, so these inputs are outside the supported range there.
#define ATV_REQUIRE_EXTENDED_PRECISION()                                                                               \
    if constexpr (std::numeric_limits<long double>::digits <= std::numeric_limits<double>::digits)                     \
    GTEST_SKIP() << "long double has only the precision of double on this platform"
