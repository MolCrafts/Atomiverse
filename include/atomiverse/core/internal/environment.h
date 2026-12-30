/// @file core/internal/environment.h
/// @brief Reads environment variables.
#pragma once

#include <cstdlib>

namespace ATV::detail
{

/// @brief Value of an environment variable.
/// @param name Name of the variable.
/// @return Its text, or null when it is not set.
inline const char* environment(const char* name)
{
    // getenv is only unsafe next to a thread that calls setenv. The programs
    // here set variables before they start threads, and the library never does.
    return std::getenv(name); // NOLINT(concurrency-mt-unsafe): no thread changes the environment
}

} // namespace ATV::detail
