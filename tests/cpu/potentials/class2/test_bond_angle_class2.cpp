#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "bonded_derivatives.h"
#include <gtest/gtest.h>

using namespace ATV;
namespace {
using Positions = std::array<Vec3, 3>;
const Positions points{Vec3{-0.7, 0.2, 0.9}, Vec3{0.1, 0.5, -0.2},
                       Vec3{1.3, 1.1, 0.5}};
const std::array<TagInt, 3> tags{91, 17, 48};

cpu::Frame molecule() {
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_tag)[i] = tags[i];
        // Store the first leg across a periodic boundary.
        f.span(kAtom_x)[i] = points[i].x() + (i == 0 ? 12 : 0);
        f.span(kAtom_y)[i] = points[i].y();
        f.span(kAtom_z)[i] = points[i].z();
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    return f;
}

} // namespace

TEST(BondClass2, QuarticDerivative) {
    auto frame = molecule();
    frame.add_bond(tags[0], tags[1], 87);
    cpu::BondClass2 bond({{87, 0.85, 2.4, -1.7, 3.8}, {3, 0, 0, 0, 0}});
    test::check_derivatives(
        frame, bond, kEnergyBond, points, [](const Positions& x) {
            const double dr = (x[1] - x[0]).norm() - 0.85;
            return 2.4 * std::pow(dr, 2) - 1.7 * std::pow(dr, 3)
                   + 3.8 * std::pow(dr, 4);
        });
}

TEST(AngleClass2, SeparateBBandBAReferences) {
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
TEST(AngleClass2, NearlyLinearUsesLammpsSineFloor) {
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

TEST(BondClass2, MissingTypeAfterTopologyChange) {
    auto frame = molecule();
    frame.add_bond(tags[0], tags[1], 87);
    cpu::BondClass2 bond({{87, 1, 2, 3, 4}});
    cpu::Context runtime;
    bond.build({runtime, frame});
    bond.launch({runtime, frame, 0, 0});
    const double initial = frame.meta.get(kEnergy);
    frame.add_bond(tags[1], tags[2], 86);
    EXPECT_THROW(bond.launch({runtime, frame, 0, 1}), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), initial);
    EXPECT_THROW(bond.launch({runtime, frame, 0, 1}), std::invalid_argument);
}

TEST(AngleClass2, ZeroLengthLegThrowsBeforeForceTally) {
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
