#pragma once
#include <vector>

// Only included in the standalone diagnostic build.
namespace ATV::internal {
inline thread_local std::vector<double> esp_samples;
}
