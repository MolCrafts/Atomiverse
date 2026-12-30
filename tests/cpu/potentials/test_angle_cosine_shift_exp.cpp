#include "atomiverse/cpu/potentials/angle_cosine_shift_exp.h"
#include "support/reference.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using Bend = cpu::AngleCosineShiftExp;

struct AngleCosineShiftExp : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        const double xyz[4][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {0.125, 1, 9.875}, {1.5, 0.125, 9.75}};
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 4);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleCosineShiftExp, LaunchSumsOverlappingMixedTypesAndTail)
{
    // LAMMPS 2025.7.22.4.0, units lj, pair_style zero 3.5, periodic cube 10.
    // cosine/shift/exp 5 107 .0009 (1 2 3), 3.25 119 8 (1 2 4), run 0,
    // norm no. Row 16 is the pair, row 2 the first bend alone. See Python
    // test for the complete ordering of pe, eangle, f and pressure * volume.
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 20>, 38>>("angle_cosine_shift_exp");
    for (int i = 0; i < 8; ++i)
    {
        frame.add_angle(0, 1, 3, 2);
        frame.add_angle(0, 1, 2, 0);
    }
    constexpr double rad = std::numbers::pi / 180;
    Bend angle({5, 0, 3.25}, {107 * rad, 0, 119 * rad}, {0.0009, 0, 8});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    auto check = [&](double actual, int column) {
        const double expected = 8 * pins[16][column] + pins[2][column];
        EXPECT_NEAR(actual, expected, 1e-8 * std::abs(expected));
    };
    check(frame.meta.get(kEnergy), 0);
    check(frame.meta.get(kEnergyAngle), 1);
    for (int i = 0; i < 4; ++i)
    {
        check(frame.span(kAtom_fx)[i], 2 + 3 * i);
        check(frame.span(kAtom_fy)[i], 3 + 3 * i);
        check(frame.span(kAtom_fz)[i], 4 + 3 * i);
    }
    for (int i = 0; i < 6; ++i)
        check(frame.meta.get(kStress)[i], 14 + i);
}
} // namespace
