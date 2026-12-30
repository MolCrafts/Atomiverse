/// @brief Liquid with alternating charges and permanent dipoles for pair and angle cases.
#pragma once

#include "../host.h"
#include "atomiverse/cpu/frame/point_dipole.h"

namespace atv_perf::component
{
constexpr Workload kDipolarLiquid{[](int side) {
                                      auto frame = liquid(side);
                                      for (auto key : cpu::kPointMoments)
                                          frame.block("atoms").insert(key.key, cpu::kMomentColumn);
                                      auto q = values(frame, kAtom_charge);
                                      auto x = values(frame, cpu::kPointMoments[0]);
                                      auto y = values(frame, cpu::kPointMoments[1]);
                                      auto z = values(frame, cpu::kPointMoments[2]);
                                      for (int i = 0; i < frame.nlocal(); ++i)
                                      {
                                          q[i] = i % 2 ? -.25 : .25;
                                          x[i] = i % 2 ? -.1 : .12;
                                          y[i] = i % 2 ? .18 : -.09;
                                          z[i] = i % 2 ? .07 : .2;
                                      }
                                      return frame;
                                  },
                                  36, 10, 0.002};
} // namespace atv_perf::component
