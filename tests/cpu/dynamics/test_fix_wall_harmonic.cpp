#include "atomiverse/cpu/dynamics/fix_wall_harmonic.h"
#include "wall_lj_helpers.h"

using ATV::cpu::md::FixWallHarmonic;

TEST(FixWallHarmonic, ConstructorRejectsInvalidGeometryAndCoefficients)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(FixWallHarmonic(-1, 1, 0, 1, 4), std::invalid_argument);
    EXPECT_THROW(FixWallHarmonic(3, 1, 0, 1, 4), std::invalid_argument);
    EXPECT_THROW(FixWallHarmonic(0, 0, 0, 1, 4), std::invalid_argument);
    EXPECT_THROW(FixWallHarmonic(0, 1, inf, 1, 4), std::invalid_argument);
    for (double value : {0., -1., inf, std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(FixWallHarmonic(0, 1, 0, value, 4), std::invalid_argument);
        EXPECT_THROW(FixWallHarmonic(0, 1, 0, 1, value), std::invalid_argument);
    }
}

TEST(FixWallHarmonic, LaunchAddsRequestedOwnedContributions)
{
    // U = epsilon (c-d)^2, inward force = -dU/dd.
    atv_test::check_faces<FixWallHarmonic>([](double d) { return 1.25 * std::pow(4 - d, 2); },
                                           [](double d) { return 10 - 2.5 * d; }, 1.25);
}

TEST(FixWallHarmonic, LaunchRejectsContactWithoutPartialWrites)
{
    using namespace ATV;
    cpu::Context ctx;
    cpu::Frame frame(2);
    FixWallHarmonic wall(0, -1, 8, 1.25, 4);
    auto x = frame.span(kAtom_x);
    x[0] = 9.5;
    x[1] = 13;
    auto fx = frame.span(kAtom_fx);
    fx[0] = fx[1] = 0;
    frame.meta.get(kEnergy) = 0;
    auto& stress = frame.meta.get(kStress);
    stress[0] = 0;
    // LAMMPS 22 Jul 2025 Update 4, units lj, pair zero, one atom at x=9.5,
    // fix w all wall/harmonic xlo 8 1.25 1 4 units box, run 0. The second
    // atom is outside the cutoff. Pin f_w, fx, f_w[1] and Pxx(fix)*volume.
    wall.launch({ctx, frame, 0, 0, true, true});
    for (double bad : {8., 7.75})
    {
        x[1] = bad;
        EXPECT_THROW(wall.launch({ctx, frame, 0, 0, true, true}), std::runtime_error);
        EXPECT_EQ(frame.meta.get(kEnergy), 7.8125);
        EXPECT_EQ(fx[0], 6.25);
        EXPECT_EQ(fx[1], 0);
        EXPECT_EQ(wall.last_reaction(), -6.25);
        EXPECT_EQ(stress[0], 9.375);
    }
}
