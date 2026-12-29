/// @file src/core/cleanup.cpp
/// @brief Implementation of log_dropped_exception().
#include "atomiverse/core/internal/cleanup.h"

#include "atomiverse/core/log.h"

#include <exception>

namespace ATV::detail
{

void log_dropped_exception(const char* owner) noexcept
{
    try
    {
        throw;
    }
    catch (const std::exception& e)
    {
        ATV_ERROR("{}: cleanup failed: {}", owner, e.what());
    }
    catch (...)
    {
        ATV_ERROR("{}: cleanup failed with an unknown exception", owner);
    }
}

} // namespace ATV::detail
