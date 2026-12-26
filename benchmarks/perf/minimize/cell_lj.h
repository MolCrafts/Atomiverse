#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include <cmath>

namespace {
using namespace ATV;
constexpr double kLjCutoff = 2.5, kLjSkin = 0.3;
const double kFccA = std::cbrt(4.0 / 0.8); // fcc at reduced density 0.8
constexpr double kFccBasis[4][3] = {
    {0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};

cpu::Frame lj_frame(int side) {
    const int n = 4 * side * side * side;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * kFccA);
    for (int i = 0; i < n; ++i) {
        const int cell = i / 4, b = i % 4;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_x)[i] = (cell / (side * side) + kFccBasis[b][0] + 0.25
                              + 0.04 * std::sin(i * 1.7))
                             * kFccA;
        f.span(kAtom_y)[i] = ((cell / side) % side + kFccBasis[b][1] + 0.25
                              + 0.04 * std::sin(i * 2.3))
                             * kFccA;
        f.span(kAtom_z)[i] =
            (cell % side + kFccBasis[b][2] + 0.25 + 0.04 * std::sin(i * 3.1))
            * kFccA;
    }
    return f;
}
} // namespace
