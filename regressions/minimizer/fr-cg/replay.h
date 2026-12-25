#pragma once
// Public Minimize replay for the prescribed OpenMM coordinates in REFERENCE.md.
#include <array>
#include <iomanip>
#include <iostream>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace {
using namespace ATV;
using Triple = std::array<double, 3>;

template <class Run>
void replay(Run run) {
    struct Case {
        const char* name;
        Triple spring, start;
        double alpha;
        int steps;
    };
    for (const Case& c : {Case{"anisotropic", {1, 2, 3}, {6, 5.5, 6}, 0.25, 2},
                          Case{"isotropic", {1, 1, 1}, {6, 5.5, 6}, 1, 1},
                          Case{"stationary", {1, 1, 1}, {5, 5, 5}, 1, 1},
                          Case{"restart", {1, 1, 1}, {6, 5, 5}, 3, 2}}) {
        for (int budget = 0; budget <= c.steps; ++budget) {
            cpu::Frame f(1);
            f.box = cpu::Box::cubic(20);
            f.span(kAtom_mass)[0] = 1;
            f.span(kAtom_type)[0] = 1;
            f.span(kAtom_x)[0] = c.start[0];
            f.span(kAtom_y)[0] = c.start[1];
            f.span(kAtom_z)[0] = c.start[2];
            const auto steps = run(f, c.spring, c.alpha, budget);
            std::cout << std::setprecision(17) << c.name << ' ' << steps << ' '
                      << f.span(kAtom_x)[0] << ' ' << f.span(kAtom_y)[0] << ' '
                      << f.span(kAtom_z)[0] << ' ' << f.meta.get(kEnergy) << ' '
                      << f.span(kAtom_fx)[0] << ' ' << f.span(kAtom_fy)[0]
                      << ' ' << f.span(kAtom_fz)[0] << '\n';
        }
    }
}
} // namespace
