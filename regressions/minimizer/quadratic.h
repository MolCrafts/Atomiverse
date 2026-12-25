#pragma once
// Public Minimize replay for the prescribed OpenMM coordinates in the SD and FR-CG decks.
#include <array>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace {
using namespace ATV;
using Triple = std::array<double, 3>;

struct Case {
    const char* name;
    Triple spring, start;
    double alpha;
    int steps;
    std::optional<double> max_step = std::nullopt;
};
template <class Run>
void replay_cases(Run run, std::initializer_list<Case> cases) {
    for (const Case& c : cases) {
        for (int budget = 0; budget <= c.steps; ++budget) {
            cpu::Frame f(1);
            f.box = cpu::Box::cubic(20);
            f.span(kAtom_mass)[0] = 1;
            f.span(kAtom_type)[0] = 1;
            f.span(kAtom_x)[0] = c.start[0];
            f.span(kAtom_y)[0] = c.start[1];
            f.span(kAtom_z)[0] = c.start[2];
            const auto steps = run(f, c, budget);
            std::cout << std::setprecision(17) << c.name << ' ' << steps << ' '
                      << f.span(kAtom_x)[0] << ' ' << f.span(kAtom_y)[0] << ' '
                      << f.span(kAtom_z)[0] << ' ' << f.meta.get(kEnergy) << ' '
                      << f.span(kAtom_fx)[0] << ' ' << f.span(kAtom_fy)[0]
                      << ' ' << f.span(kAtom_fz)[0] << '\n';
        }
    }
}
} // namespace
