/// @file core/internal/cleanup.h
/// @brief Run a cleanup step that must not replace the failure in flight.
///
/// Free of log.h, so .cu and .cuh files can include it.
#pragma once

namespace ATV::detail
{

/// @brief Log the exception that is being handled, at error level.
/// @param owner What was being cleaned up, for the message.
void log_dropped_exception(const char* owner) noexcept;

/// @brief Run `step` and log its exception instead of passing it on.
///
/// For a destructor and for a `catch` block that rethrows the first failure:
/// the caller cannot receive a second one, and it may be the only report of
/// an asynchronous device error.
/// @param owner What is being cleaned up, for the message.
/// @param step Callable without arguments.
template <typename Step>
void cleanup(const char* owner, Step&& step) noexcept
{
    try
    {
        step();
    }
    catch (...)
    {
        log_dropped_exception(owner);
    }
}

} // namespace ATV::detail
