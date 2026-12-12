#include "bond_angle_helpers.h"

TEST(AngleClass2, LaunchSeparateBBandBAReferences) {
    // Primary, each coupling alone, and their sum. All four reference lengths differ.
    for (int mask : {1, 2, 4, 7}) {
        SCOPED_TRACE(mask);
        auto frame = molecule();
        frame.add_angle(tags[0], tags[1], tags[2], 64);
        AngleClass2Coeff c{64,  1.7, 2.1, -0.8, 1.4,  -3.9,
                           1.2, 1.8, 2.7, -1.3, 0.95, 1.55};
        if (!(mask & 1))
            c.k2 = c.k3 = c.k4 = 0;
        if (!(mask & 2))
            c.bb_m = 0;
        if (!(mask & 4))
            c.ba_n1 = c.ba_n2 = 0;
        cpu::AngleClass2 angle({c});
        test::check_derivatives(
            frame, angle, kEnergyAngle, points, [&](const Positions& x) {
                const Vec3 a = x[0] - x[1], b = x[2] - x[1];
                const double r = a.norm(), s = b.norm();
                const double dt = std::acos(a.dot(b) / (r * s)) - 1.7;
                const double quartic = 2.1 * std::pow(dt, 2)
                                       - 0.8 * std::pow(dt, 3)
                                       + 1.4 * std::pow(dt, 4);
                const double bb = -3.9 * (r - 1.2) * (s - 1.8);
                const double ba = dt * (2.7 * (r - 0.95) - 1.3 * (s - 1.55));
                return ((mask & 1) ? quartic : 0) + ((mask & 2) ? bb : 0)
                       + ((mask & 4) ? ba : 0);
            });
    }
}
TEST(AngleClass2, LaunchNearlyLinearUsesLammpsSineFloor) {
    auto frame = molecule();
    constexpr double bend = 1e-4;
    const Positions x{Vec3{1, 0, 0}, Vec3{0, 0, 0},
                      Vec3{-std::cos(bend), std::sin(bend), 0}};
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_x)[i] = x[i].x();
        frame.span(kAtom_y)[i] = x[i].y();
        frame.span(kAtom_z)[i] = x[i].z();
    }
    frame.add_angle(tags[0], tags[1], tags[2], 8);
    cpu::AngleClass2 angle({{8, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1}});
    cpu::Context runtime;
    angle.build({runtime, frame});
    angle.launch({runtime, frame, 0, 0});
    const double theta = std::acos(-1.) - bend;
    EXPECT_NEAR(frame.span(kAtom_fy)[0],
                2 * (theta - 1) * std::sin(bend) / 0.001, 2e-10);
}

TEST(AngleClass2, LaunchZeroLengthLegThrowsBeforeForceTally) {
    auto frame = molecule();
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        frame.span(key)[0] = frame.span(key)[1];
    frame.add_angle(tags[0], tags[1], tags[2], 8);
    cpu::AngleClass2 angle({{8, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1}});
    cpu::Context runtime;
    angle.build({runtime, frame});
    try {
        angle.launch({runtime, frame, 0, 0});
        FAIL() << "expected a tuple diagnostic";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what())
                      .find("angle/class2: nonfinite energy at ordered atom "
                            "tags [91, 17, 48], type ID 8"),
                  std::string::npos);
    }
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(frame.span(key)[i], 0);
    EXPECT_EQ(frame.meta.get(kEnergyAngle), 0);
}
