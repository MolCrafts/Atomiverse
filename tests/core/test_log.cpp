/// @file tests/core/test_log.cpp
/// @brief Unit tests of core/log.h: the environment variables of `log_init`.

#include <cstdlib>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/log.h"

TEST(Log, InitRejectsUnknownLevelsAndCategoriesWithoutLevel)
{
    const auto refused = [](const char* name, const char* value) {
        // NOLINTBEGIN(concurrency-mt-unsafe): the test has one thread
        ::setenv(name, value, 1);
        EXPECT_THROW(ATV::log_init({}), std::invalid_argument) << name << '=' << value;
        ::unsetenv(name);
        // NOLINTEND(concurrency-mt-unsafe)
    };
    refused("ATV_LOG_LEVEL", "verbose");
    refused("ATV_LOG_CATEGORIES", "comm");
    refused("ATV_LOG_CATEGORIES", "comm=loud");
    EXPECT_NO_THROW(ATV::log_init({}));
}
