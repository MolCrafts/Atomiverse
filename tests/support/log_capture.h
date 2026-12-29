/// @file tests/support/log_capture.h
/// @brief Captures what an engine logger prints.
#pragma once

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>

#include <spdlog/sinks/ostream_sink.h>

#include "atomiverse/core/log.h"

namespace atv_test
{

/// @brief Captures the text of one logger while alive.
class LogCapture
{
  public:
    /// @param logger `ATV::logger` or `ATV::report_logger`.
    explicit LogCapture(spdlog::logger& (*logger)() = &ATV::logger)
        : logger_(logger), sink_(std::make_shared<spdlog::sinks::ostream_sink_mt>(out_))
    {
        // The first Runtime would call log_init and rebuild the sinks,
        // dropping ours: configure the default logging first.
        if (!ATV::log_initialized())
            ATV::log_init(ATV::LogConfig{});
        sink_->set_pattern("%v");
        logger_().sinks().push_back(sink_);
    }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;
    LogCapture(LogCapture&&) = delete;
    LogCapture& operator=(LogCapture&&) = delete;
    ~LogCapture()
    {
        auto& sinks = logger_().sinks();
        sinks.erase(std::ranges::remove(sinks, sink_).begin(), sinks.end());
    }
    std::string text()
    {
        logger_().flush();
        return out_.str();
    }

  private:
    spdlog::logger& (*logger_)();
    std::ostringstream out_;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> sink_;
};

} // namespace atv_test
