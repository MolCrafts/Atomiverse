#include "atomiverse/cpu/potentials/angle_cosine_periodic.h"
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using namespace ATV;
using Bend = cpu::AngleCosinePeriodic;

struct AngleCosinePeriodic : testing::Test
{
    cpu::Frame frame{3};
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = i;
            frame.span(kAtom_x)[i] = i == 0 ? 9 : 0;
            frame.span(kAtom_y)[i] = i == 2 ? 2 : 0;
            frame.span(kAtom_z)[i] = 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(0, 1, 2, 0);
        frame.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleCosinePeriodic, LaunchMatchesWrappedSeventhHarmonic)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, periodic cube 10, zero 3.5, cosine/periodic 5 -1 7,
    // angle 1 2 3, thermo_modify norm no, run 0: eangle, gather_atoms f, vol * pressure NULL angle.
    const double xyz[3][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {0.125, 1, 9.875}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    Bend angle({5}, {-1}, {7});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, true, true});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), 0.3791589350650016, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.013103274899862793, 1e-14);
    EXPECT_NEAR(frame.meta.get(kStress)[5], -0.2528750065744354, 1e-13);
}
} // namespace
