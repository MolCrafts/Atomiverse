#include "atomiverse/cpu/potentials/angle_cosine_shift.h"
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;

TEST(AngleCosineShift, LaunchMatchesPeriodicShift)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, periodic cube 10, pair_style zero 3.5,
    // cosine/shift 5 107, angle 1 2 3, run 0, thermo_modify norm no, eangle and f.
    cpu::Frame frame(3);
    cpu::Context context;
    frame.box = cpu::Box::cubic(10);
    const double xyz[3][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {0.125, 1, 9.875}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    frame.rebuild_tag_index(0, 3);
    frame.add_angle(0, 1, 2, 0);
    cpu::AngleCosineShift angle({5}, {107 * std::numbers::pi / 180});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), -4.757591082633388, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.01916935922842103, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[1], 0.7997882655857889, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fz)[2], -0.4531423528718418, 1e-12);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}
} // namespace
