/// @file benchmarks/perf/harness/device_none.cpp
/// @brief Device hooks of a CPU-only atv_perf: no device, nothing to wait on.
#include "perf.h"

namespace atv_perf::device
{
// NOLINTNEXTLINE(modernize-use-string-view): the CUDA build of this function composes the string
std::string fingerprint_json(int /*unused*/, std::string_view /*unused*/) { return "null"; }
void synchronize() {}
void profiler_start() {}
void profiler_stop() {}
void range_push(const char* /*unused*/) {}
void range_pop() {}
} // namespace atv_perf::device
