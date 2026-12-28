/// @file tests/core/internal/test_cleanup.cpp
/// @brief Unit tests of ATV::detail::cleanup (core/internal/cleanup.h).

#include "atomiverse/core/internal/cleanup.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

using ATV::detail::cleanup;

TEST(Cleanup, CleanupLogsTheDroppedException)
{
    testing::internal::CaptureStdout();
    cleanup("owner_a", [] { throw std::runtime_error("lost event"); });
    // NOLINTNEXTLINE(bugprone-std-exception-baseclass): the report of a foreign exception is tested
    cleanup("owner_b", [] { throw 7; });
    const std::string text = testing::internal::GetCapturedStdout();
    EXPECT_NE(text.find("owner_a: cleanup failed: lost event"), std::string::npos) << text;
    EXPECT_NE(text.find("owner_b: cleanup failed with an unknown exception"), std::string::npos) << text;
}

TEST(Cleanup, CleanupRunsTheStepAndIsSilentOnSuccess)
{
    int runs = 0;
    testing::internal::CaptureStdout();
    cleanup("owner", [&] { ++runs; });
    EXPECT_EQ(testing::internal::GetCapturedStdout(), "");
    EXPECT_EQ(runs, 1);
}

// The case it exists for: a cleanup that fails inside the handler of the first
// failure leaves that failure to be rethrown.
TEST(Cleanup, CleanupKeepsTheExceptionInFlight)
{
    const auto fail = [] {
        try
        {
            throw std::invalid_argument("first");
        }
        catch (...)
        {
            cleanup("owner", [] { throw std::runtime_error("second"); });
            throw;
        }
    };
    testing::internal::CaptureStdout();
    EXPECT_THROW(fail(), std::invalid_argument);
    EXPECT_NE(testing::internal::GetCapturedStdout().find("second"), std::string::npos);
}
