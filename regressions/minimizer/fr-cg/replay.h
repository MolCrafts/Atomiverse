#pragma once
#include "../quadratic.h"
namespace {
template <class Run>
void replay(Run run) {
    replay_cases([&](cpu::Frame& f, const Case& c,
                     int budget) { return run(f, c.spring, c.alpha, budget); },
                 {Case{"anisotropic", {1, 2, 3}, {6, 5.5, 6}, 0.25, 2},
                  Case{"isotropic", {1, 1, 1}, {6, 5.5, 6}, 1, 1},
                  Case{"stationary", {1, 1, 1}, {5, 5, 5}, 1, 1},
                  Case{"restart", {1, 1, 1}, {6, 5, 5}, 3, 2}});
}
} // namespace
