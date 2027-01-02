#pragma once
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <span>

namespace atv_test::semiempirical
{
inline ATV::cpu::Frame gfn1_benzene()
{
    using namespace ATV;
    cpu::Frame frame(12);
    frame.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 12; ++i)
    {
        const double angle = (i % 6) * std::numbers::pi / 3;
        const double radius = i < 6 ? 1.397 : 2.48;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = i < 6 ? 12.011 : 1.008;
        frame.span(kAtom_atomic_number)[i] = i < 6 ? 6 : 1;
        frame.span(kAtom_x)[i] = radius * std::cos(angle);
        frame.span(kAtom_y)[i] = radius * std::sin(angle);
        frame.span(kAtom_z)[i] = 0.;
    }
    return frame;
}

inline double benzene_order(int i, int j)
{
    // tblite 0.8.0, GFN1-xTB, neutral singlet at 300 K, accuracy 0.0001,
    // xyz [Angstrom] above divided by 0.529177210903. The first carbon
    // and hydrogen rows of bond-orders give the four angular separations
    // of each block. Keep even the entries omitted by xtb 6.8.0 --wbo.
    constexpr std::array cc{0., 1.441817570461083, 0.000765881038672, 0.113991759811031};
    constexpr std::array ch{0.975087275062890, 0.001394014080132, 0.009362050186689, 0.000130406647444};
    constexpr std::array hh{0., 0.002814762845595, 0.000497242212191, 0.000313454366002};
    const int d = std::abs(i % 6 - j % 6);
    const auto& row = (i < 6) != (j < 6) ? ch : (i < 6 ? cc : hh);
    return row[std::min(d, 6 - d)];
}

inline void check_thermal_water_orders(std::span<const double> orders)
{
    // tblite 0.8.0 GFN1-xTB, neutral make_water() in Angstrom divided by
    // 0.529177210903, accuracy 0.0001, 10000 K with SI kB / 27.211386245988 in Eh/K.
    ASSERT_EQ(orders.size(), 9U);
    EXPECT_NEAR(orders[1], 0.892154736386081, 1e-5);
    EXPECT_NEAR(orders[2], 0.892199239654195, 1e-5);
    EXPECT_NEAR(orders[5], 0.000476687153883, 1e-5);
}
} // namespace atv_test::semiempirical
