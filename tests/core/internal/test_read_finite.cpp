/// @file tests/core/internal/test_read_finite.cpp
/// @brief Unit tests of core/internal/read_finite.h.

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <vector>

#include "atomiverse/core/internal/read_finite.h"

using ATV::detail::read_finite;

namespace
{
constexpr double kUntouched = 7;
}

TEST(ReadFinite, ReadsNumbersBelowTheNormalRange)
{
    // The tail of a tabulated projector. libc++ fails the stream at the second number.
    std::istringstream in(" 1.5 3.207666806E-314\n-4.9e-324 1e-400 -2");
    for (const double expected : {1.5, 3.207666806e-314, -4.9e-324, 0.0, -2.0})
    {
        double value = kUntouched;
        ASSERT_TRUE(read_finite(in, value)) << expected;
        EXPECT_EQ(value, expected);
    }
    double value = kUntouched;
    EXPECT_FALSE(read_finite(in, value));
}

TEST(ReadFinite, RefusesWhatIsNoFiniteNumber)
{
    for (const char* text : {"", "  ", "x", "nan", "inf", "1e400", "-1e400", "-"})
    {
        std::istringstream in(text);
        double value = kUntouched;
        EXPECT_FALSE(read_finite(in, value)) << text;
        EXPECT_TRUE(in.fail()) << text;
    }
}

TEST(ReadFinite, StopsBehindTheNumber)
{
    for (const char* text : {"3e-314 word", "3e-314word", " 1.5word"})
    {
        std::istringstream in(text);
        double value = kUntouched;
        ASSERT_TRUE(read_finite(in, value)) << text;
        std::string rest;
        in >> rest;
        EXPECT_EQ(rest, "word") << text;
    }
}
