/// @file benchmarks/perf/harness/device_none.cpp
/// @brief Device hooks of a CPU-only atv_perf: no device, nothing to wait on.
#include "perf.h"

namespace atv_perf::device {
std::string fingerprint_json(int, std::string_view) { return "null"; }
void synchronize() {}
void profiler_start() {}
void profiler_stop() {}
void range_push(const char*) {}
void range_pop() {}
} // namespace atv_perf::device
