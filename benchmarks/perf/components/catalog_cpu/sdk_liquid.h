/// @brief Three-type liquid for the Gaussian, cubic and SDK pair cases.
#pragma once

#include "../host.h"

namespace atv_perf::component
{
constexpr Workload kSdkLiquid{[](int side) {
                                  auto frame = liquid(side);
                                  auto types = values(frame, kAtom_type);
                                  for (int i = 0; i < frame.nlocal(); ++i)
                                      types[i] = i % 3;
                                  return frame;
                              },
                              36, 100, 0.002};
} // namespace atv_perf::component
