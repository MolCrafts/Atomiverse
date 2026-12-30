#pragma once
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include <array>
#include <vector>

namespace atv_test
{
// X2C reference geometries in Å, with hydrogens following the first atom.
inline ATV::cpu::Frame x2c_hessian_frame(int element, const std::vector<std::array<double, 3>>& xyz)
{
    using namespace ATV;
    cpu::Frame frame(static_cast<int>(xyz.size()));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? element : 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    frame.box = cpu::Box::cubic(20.);
    return frame;
}

inline ATV::cpu::Frame hessian_water()
{
    using namespace ATV;
    cpu::Frame f(3);
    constexpr double xyz[3][3] = {{.05, .02, .11}, {.03, .80, -.47}, {-.06, -.72, -.51}};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        f.span(kAtom_x)[i] = xyz[i][0];
        f.span(kAtom_y)[i] = xyz[i][1];
        f.span(kAtom_z)[i] = xyz[i][2];
    }
    f.box = cpu::Box::cubic(40.);
    return f;
}

// O 3d(z²) and H1 1s for def2-SVP, O 1s and H1 1s for STO-3G.
// RHF doubles the first outer product. UHF takes one per spin.
inline xt::xtensor<double, 2> occupied_density(int n, int i, int j, double a, double b)
{
    xt::xtensor<double, 2> p = xt::zeros<double>({n, n});
    p(i, i) = a * a;
    p(i, j) = p(j, i) = a * b;
    p(j, j) = b * b;
    return p;
}
} // namespace atv_test
