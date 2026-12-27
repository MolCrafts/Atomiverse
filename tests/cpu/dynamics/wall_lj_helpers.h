#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace atv_test {
using namespace ATV;

template <class Wall, class... Extra>
void invalid_wall(Extra... extra) {
    const auto inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(Wall(-1, 1, 0, 1, 1, extra..., 2), std::invalid_argument);
    EXPECT_THROW(Wall(3, 1, 0, 1, 1, extra..., 2), std::invalid_argument);
    EXPECT_THROW(Wall(0, 0, 0, 1, 1, extra..., 2), std::invalid_argument);
    EXPECT_THROW(Wall(0, 1, inf, 1, 1, extra..., 2), std::invalid_argument);
    for (double value :
         {0., -1., inf, std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(Wall(0, 1, 0, value, 1, extra..., 2),
                     std::invalid_argument);
        EXPECT_THROW(Wall(0, 1, 0, 1, value, extra..., 2),
                     std::invalid_argument);
        EXPECT_THROW(Wall(0, 1, 0, 1, 1, extra..., value),
                     std::invalid_argument);
    }
}

template <class Wall, class... Coeff>
void check_faces(auto v, auto force_at, Coeff... coeff) {
    cpu::Context ctx;
    const ColKey<StorageReal> pos[] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<AccReal> force[] = {kAtom_fx, kAtom_fy, kAtom_fz};
    for (int axis : {0, 1, 2})
        for (int side : {-1, 1}) {
            Wall wall(axis, side, 8, coeff..., 4);
            for (double d : {1.5, 2., 3., 5., 4., 2.5})
                for (bool want_f : {false, true})
                    for (bool want_w : {false, true}) {
                        cpu::Frame f(2);
                        f.set_nlocal(1);
                        f.set_nghost(1);
                        f.span(pos[axis])[0] = 8 - side * d;
                        f.span(pos[axis])[1] = 8;
                        for (auto key : force)
                            f.span(key)[0] = 2;
                        f.meta.get(kEnergy) = 1;
                        auto& w = f.meta.get(kStress);
                        for (int k = 0; k < 6; ++k)
                            w[k] = 3;
                        wall.launch({ctx, f, 0, 0, want_f, want_w});
                        const double g = d < 4 ? force_at(d) : 0;
                        EXPECT_NEAR(f.meta.get(kEnergy),
                                    1 + (d < 4 ? v(d) - v(4) : 0), 1e-12);
                        EXPECT_NEAR(wall.last_reaction(), side * g, 1e-12);
                        for (int k = 0; k < 3; ++k)
                            EXPECT_NEAR(
                                f.span(force[k])[0],
                                2 - (want_f && axis == k ? side * g : 0),
                                1e-12);
                        for (int k = 0; k < 6; ++k)
                            EXPECT_NEAR(w[k],
                                        3 + (want_w && axis == k ? d * g : 0),
                                        1e-12);
                    }
            cpu::Frame empty(0);
            wall.launch({ctx, empty, 0, 0});
            EXPECT_EQ(wall.last_reaction(), 0);
        }
}

template <class Wall>
void wall_faces(int p, int q, double a, double b) {
    const auto v = [&](double d) {
        return a / std::pow(d, p) - b / std::pow(d, q);
    };
    check_faces<Wall>(
        v,
        [&](double d) {
            return (p * a / std::pow(d, p) - q * b / std::pow(d, q)) / d;
        },
        0.5, 2);
}

template <class Wall, class... Extra>
void rejected_slab(Extra... extra) {
    cpu::Context ctx;
    cpu::Frame f(3);
    Wall wall(2, 1, 6, 1, 1, extra..., 4);
    auto z = f.span(kAtom_z);
    z[0] = 5;
    z[2] = 7;
    f.meta.get(kEnergy) = 3;
    f.meta.get(kStress)[2] = 2;
    f.span(kAtom_fz)[0] = 1;
    for (double bad : {6., 7.}) {
        z[1] = bad;
        try {
            wall.launch({ctx, f, 0, 0});
            FAIL() << "expected invalid contact";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("atom 1 "), std::string::npos);
        }
        EXPECT_EQ(f.meta.get(kEnergy), 3);
        EXPECT_EQ(f.meta.get(kStress)[2], 2);
        EXPECT_EQ(f.span(kAtom_fz)[0], 1);
    }
}
} // namespace atv_test
