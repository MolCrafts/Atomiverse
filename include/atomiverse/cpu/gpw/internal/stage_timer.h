/// @file cpu/gpw/internal/stage_timer.h
/// @brief Wall time of the steps of a solve, for `ATV_GPW_PROF`.
#pragma once

#include <chrono>

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/log.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Logs the time since the previous mark, and nothing when
///        the environment variable `ATV_GPW_PROF` is not set.
class StageTimer
{
  public:
    /// @param title Text at the start of every line.
    /// @param enabled Set to false on the processes that stay silent.
    explicit StageTimer(const char* title, bool enabled = true)
        : title_(title), enabled_(enabled && ATV::detail::environment("ATV_GPW_PROF") != nullptr), last_(now_())
    {
    }

    /// @brief End the step @p step.
    void mark(const char* step)
    {
        if (!enabled_)
            return;
        const auto now = now_();
        ATV_INFO_CAT("gpw", "{} {:<14} {:.1f} ms", title_, step,
                     std::chrono::duration<double, std::milli>(now - last_).count());
        last_ = now;
    }

  private:
    using Clock = std::chrono::steady_clock;
    static Clock::time_point now_() { return Clock::now(); }

    const char* title_;
    bool enabled_;
    Clock::time_point last_;
};

} // namespace ATV::cpu::gpw::internal
