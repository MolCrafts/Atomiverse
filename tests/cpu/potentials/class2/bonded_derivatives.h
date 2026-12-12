#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/component/component.h"
#include <gtest/gtest.h>

namespace ATV::test {
// Differentiate an independent potential with respect to every coordinate and
// every strain component. Use unwrapped coordinates for the strain derivative.
template <std::size_t N, class Potential, class Key, class Energy>
void check_derivatives(cpu::Frame& f, Potential& potential, Key parent,
                       const std::array<ATV::Vec3, N>& points, Energy energy) {
    cpu::Context runtime;
    potential.build({runtime, f});
    f.meta.get(kEnergy) = 5;
    f.meta.get(parent) = 2;
    f.meta.get(kStress).fill(0);
    potential.launch({runtime, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy) - 5, energy(points), 2e-13);
    EXPECT_NEAR(f.meta.get(parent) - 2, energy(points), 2e-13);
    const double h = 1e-6;
    for (std::size_t i = 0; i < N; ++i) {
        const Vec3 force{f.span(kAtom_fx)[i], f.span(kAtom_fy)[i],
                         f.span(kAtom_fz)[i]};
        for (int axis = 0; axis < 3; ++axis) {
            auto plus = points, minus = points;
            plus[i][axis] += h;
            minus[i][axis] -= h;
            EXPECT_NEAR(force[axis], (energy(minus) - energy(plus)) / (2 * h),
                        3e-8);
        }
    }
    const int first[]{0, 1, 2, 0, 0, 1}, second[]{0, 1, 2, 1, 2, 2};
    for (int v = 0; v < 6; ++v) {
        auto plus = points, minus = points;
        for (std::size_t i = 0; i < N; ++i) {
            plus[i][second[v]] += h * points[i][first[v]];
            minus[i][second[v]] -= h * points[i][first[v]];
        }
        EXPECT_NEAR(f.meta.get(kStress)[v],
                    (energy(minus) - energy(plus)) / (2 * h), 3e-8);
    }
    potential.destroy({runtime, f});
}
} // namespace ATV::test
