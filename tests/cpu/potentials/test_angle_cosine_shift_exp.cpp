#include "atomiverse/cpu/potentials/angle_cosine_shift_exp.h"
#include "support/reference.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using Bend = cpu::AngleCosineShiftExp;

struct AngleCosineShiftExp : testing::Test
{
    // LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, atom_style molecular,
    // periodic cube 10, pair_style zero 3.5, angle_style cosine/shift/exp,
    // thermo_modify norm no, run 0. Angle 1 2 3, plus 1 2 4 for the mixed row.
    // Columns: pe, eangle, gather_atoms f in tag order (fourth atom zero-padded),
    // volume * compute pressure NULL angle in xx yy zz xy xz yz order.
    using Row = std::array<double, 20>;
    using Pins = std::array<Row, 38>;
    const Pins pins = atv_test::Reference::load<Pins>("angle_cosine_shift_exp");
    static constexpr double rad = std::numbers::pi / 180;
    static constexpr double roundoff = 32 * std::numeric_limits<double>::epsilon() * 5;
    static constexpr double xyz[4][3] = {{9.125, 0.25, 1.25}, {0.25, 9.75, 0.5}, {0.125, 1, 9.875}, {1.5, 0.125, 9.75}};
    cpu::Frame frame{4};
    cpu::Context context;

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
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

    enum class Geometry
    {
        General,
        Straight,
        NearStraight,
        Minimum,
        Displaced
    };

    void check_launch(Bend& angle, const Row& expected, Geometry geometry = Geometry::General)
    {
        frame.meta.get(kEnergy) = frame.meta.get(kEnergyAngle) = 0;
        frame.meta.get(kStress).fill(0);
        for (int i = 0; i < 4; ++i)
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        angle.build({context, frame});
        angle.launch({context, frame, 0, 0, true, true});
        angle.destroy({context, frame});

        // The axial left arm has no longitudinal force. At the minimum and
        // straight bend all derivatives vanish. Bound projection cancellation
        // at the scale Umin/h, including the sine floor for both linear cases.
        const bool regularized = geometry == Geometry::Straight || geometry == Geometry::NearStraight;
        const bool stationary = geometry == Geometry::Straight || geometry == Geometry::Minimum;
        const double bound = regularized ? roundoff / 0.001 : roundoff;
        auto check = [&](double actual, int column) {
            SCOPED_TRACE(column);
            const double pin = expected[column];
            if (pin == 0 || (column == 2 && geometry != Geometry::General) || (column >= 2 && stationary))
            {
                EXPECT_NEAR(pin, 0, bound);
                EXPECT_NEAR(actual, 0, bound);
            }
            else
            {
                EXPECT_NEAR(actual, pin, 1e-8 * std::abs(pin));
            }
        };
        check(frame.meta.get(kEnergy), 0);
        check(frame.meta.get(kEnergyAngle), 1);
        int axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            double total = 0;
            for (int i = 0; i < 4; ++i)
            {
                const double force = frame.span(key)[i];
                check(force, 2 + 3 * i + axis);
                total += force;
            }
            EXPECT_NEAR(total, 0, bound);
            ++axis;
        }
        const auto& stress = frame.meta.get(kStress);
        for (int i = 0; i < 6; ++i)
            check(stress[i], 14 + i);
        EXPECT_NEAR(stress[0] + stress[1] + stress[2], 0, bound);
    }

    void align_left_arm()
    {
        frame.span(kAtom_x)[0] = 9.25;
        frame.span(kAtom_y)[0] = 9.75;
        frame.span(kAtom_z)[0] = frame.span(kAtom_z)[2] = 0.5;
    }
};

TEST_F(AngleCosineShiftExp, LaunchMatchesSignedShapesAcrossMinimum)
{
    // Rows 0–15 alternate between the two endpoints on either side of 107 degrees.
    int row = 0;
    for (double shape : {0., 0.0009, -0.0009, 0.001, -0.001, 0.005, 8., -4.})
    {
        for (int end : {2, 3})
        {
            SCOPED_TRACE(row);
            frame.span(kAtom_x)[2] = xyz[end][0];
            frame.span(kAtom_y)[2] = xyz[end][1];
            frame.span(kAtom_z)[2] = xyz[end][2];
            Bend angle({5}, {107 * rad}, {shape});
            check_launch(angle, pins[row++]);
        }
    }
}

TEST_F(AngleCosineShiftExp, LaunchSumsOverlappingMixedTypesAndTail)
{
    // Row 16 adds a second type at the same vertex to row 2.
    frame.add_angle(0, 1, 3, 2);
    Bend angle({5, 0, 3.25}, {107 * rad, 0, 119 * rad}, {0.0009, 0, 8});
    check_launch(angle, pins[16]);

    for (int i = 1; i < 8; ++i)
    {
        frame.add_angle(0, 1, 2, 0);
        frame.add_angle(0, 1, 3, 2);
    }
    frame.add_angle(0, 1, 2, 0);
    Row expected{};
    for (std::size_t i = 0; i < expected.size(); ++i)
        expected[i] = 8 * pins[16][i] + pins[2][i];
    check_launch(angle, expected);
}

TEST_F(AngleCosineShiftExp, LaunchRegularizesStraightAndNearlyStraightBends)
{
    align_left_arm();
    frame.span(kAtom_x)[2] = 1.5;
    int row = 17;
    for (double shape : {0.0009, 8., -4.})
    {
        SCOPED_TRACE(shape);
        frame.span(kAtom_y)[2] = 9.75;
        Bend angle({5}, {107 * rad}, {shape});
        check_launch(angle, pins[row], Geometry::Straight);
        frame.span(kAtom_y)[2] = 9.7505;
        check_launch(angle, pins[row + 1], Geometry::NearStraight);
        row += 7;
    }
}

TEST_F(AngleCosineShiftExp, LaunchMatchesEquilibriumCurvature)
{
    // Each pair of regularized bends precedes five offsets about 90 degrees.
    // dE/dtheta = -F_right . dr_right/dtheta. Differentiate both torques
    // with the fourth-order centered stencil and compare with E''(theta0).
    align_left_arm();
    constexpr double step = 0.0005;
    constexpr std::array weights{1, -8, 0, 8, -1};
    int row = 19;
    for (double shape : {0.0009, 8., -4.})
    {
        SCOPED_TRACE(shape);
        double curvature = 0;
        double reference = 0;
        for (int i = -2; i <= 2; ++i)
        {
            SCOPED_TRACE(i);
            const double theta = std::numbers::pi / 2 + i * step;
            const double dx = 1.5 * std::sin(theta);
            const double dy = 1.5 * std::cos(theta);
            frame.span(kAtom_x)[2] = 0.25 - dy;
            frame.span(kAtom_y)[2] = (9.75 + dx) - 10;
            const auto& pin = pins[row + i + 2];
            Bend angle({5}, {std::numbers::pi / 2}, {shape});
            check_launch(angle, pin, i == 0 ? Geometry::Minimum : Geometry::Displaced);
            const double torque = dx * frame.span(kAtom_fx)[2] + dy * frame.span(kAtom_fy)[2];
            if (i == 0)
            {
                EXPECT_NEAR(frame.meta.get(kEnergyAngle), -5, 1e-12);
                EXPECT_NEAR(torque, 0, roundoff);
            }
            curvature -= weights[i + 2] * torque;
            reference -= weights[i + 2] * (dx * pin[8] + dy * pin[9]);
        }
        curvature /= 12 * step;
        reference /= 12 * step;
        const double exact =
            std::abs(shape) < 0.001 ? 5 * (2 + shape) / 4 : 2.5 * shape * std::exp(shape) / std::expm1(shape);
        EXPECT_NEAR(curvature, exact, 1e-8 * std::abs(exact));
        EXPECT_NEAR(reference, exact, 1e-8 * std::abs(exact));
        EXPECT_NEAR(curvature, reference, 1e-8 * std::abs(reference));
        row += 7;
    }
}

TEST_F(AngleCosineShiftExp, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(Bend({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1, 2}, {0}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({NAN}, {1}, {0}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {INFINITY}, {0}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {-INFINITY}), std::invalid_argument);
}

TEST_F(AngleCosineShiftExp, LaunchRejectsMissingType)
{
    Bend angle({5}, {1}, {0});
    angle.build({context, frame});
    for (int bad : {-1, 1})
    {
        frame.span(kAtom_angle_type)(1, 0) = bad;
        EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
    }
}

TEST_F(AngleCosineShiftExp, LaunchRejectsCollapsedArm)
{
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        frame.span(key)[2] = frame.span(key)[1];
    Bend angle({5}, {1}, {-4});
    angle.build({context, frame});
    EXPECT_THROW(angle.launch({context, frame, 0, 0, true, false}), std::runtime_error);
}

TEST_F(AngleCosineShiftExp, LaunchKeepsDeepNarrowWellWithoutGradients)
{
    // At a right angle with theta0 = pi/2 the normalized well is exactly
    // -Umin even when exp(a) would overflow.
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        frame.span(key)[0] = frame.span(key)[1] = frame.span(key)[2] = 0;
    frame.span(kAtom_x)[0] = 1;
    frame.span(kAtom_y)[2] = 1;
    Bend angle({5}, {std::numbers::pi / 2}, {1000});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}

TEST_F(AngleCosineShiftExp, LaunchSeparatesForceAndVirialRequests)
{
    // Same periodic triplet as row 0, a=0 is the displaced cosine limit.
    Bend angle({5}, {107 * std::numbers::pi / 180}, {0});
    angle.build({context, frame});
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_NEAR(frame.meta.get(kStress)[3], pins[0][17], 1e-12);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    frame.meta.get(kStress).fill(0);
    angle.launch({context, frame, 0, 0, true, false});
    EXPECT_NEAR(frame.span(kAtom_fy)[0], pins[0][3], 1e-12);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], 0);
}
} // namespace
