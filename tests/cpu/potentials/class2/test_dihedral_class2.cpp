#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "bonded_derivatives.h"

using namespace ATV;
namespace {
using Positions = std::array<Vec3, 4>;
const Positions points{Vec3{-0.7, 1.1, 0.5}, Vec3{0.1, -0.1, 0.2},
                       Vec3{1.5, 0.3, -0.5}, Vec3{2.6, 0.8, 1.2}};
const std::array<TagInt, 4> tags{91, 17, 48, 31};

cpu::Frame molecule(const Positions& x) {
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(20);
    for (int i = 0; i < 4; ++i) {
        frame.span(kAtom_tag)[i] = tags[i];
        frame.span(kAtom_x)[i] = x[i].x() + (i == 3 ? 20 : 0);
        frame.span(kAtom_y)[i] = x[i].y();
        frame.span(kAtom_z)[i] = x[i].z();
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);
    frame.add_dihedral(tags[0], tags[1], tags[2], tags[3], 78);
    return frame;
}

// Independent signed-angle construction from projections normal to 2→3.
// Differentiate this energy, not the kernel's clamped acos/force expressions.
double energy(const DihedralClass2Coeff& c, const Positions& x) {
    const auto a = x[0] - x[1], b = x[2] - x[1], d = x[3] - x[2];
    const auto axis = b.normalized();
    const auto left = a - axis * a.dot(axis), right = d - axis * d.dot(axis);
    const double phi = std::atan2(axis.dot(left.cross(right)), left.dot(right));
    const double theta1 = std::acos(a.normalized().dot(axis)),
                 theta2 = std::acos(-axis.dot(d.normalized()));
    double e = c.aat_m * (theta1 - c.aat_theta1) * (theta2 - c.aat_theta2)
                   * std::cos(phi)
               + c.bb13_n * (a.norm() - c.bb13_r1) * (d.norm() - c.bb13_r3);
    for (int j = 0; j < 3; ++j) {
        const double harmonic = (j + 1) * phi;
        e += c.k[j] * (1 - std::cos(harmonic - c.phase[j]));
        e += std::cos(harmonic)
             * (c.mbt_a[j] * (b.norm() - c.mbt_r2)
                + c.ebt_b[j] * (a.norm() - c.ebt_r1)
                + c.ebt_c[j] * (d.norm() - c.ebt_r3)
                + c.at_d[j] * (theta1 - c.at_theta1)
                + c.at_e[j] * (theta2 - c.at_theta2));
    }
    return e;
}
void check(const DihedralClass2Coeff& c, const Positions& x) {
    auto frame = molecule(x);
    cpu::DihedralClass2 term({c});
    test::check_derivatives(
        frame, term, kEnergyDihedral, x,
        [&](const Positions& displaced) { return energy(c, displaced); });
}
} // namespace

TEST(DihedralClass2, LaunchSignedPhase) {
    DihedralClass2Coeff c{};
    c.type_id = 78;
    c.k = {1.7, -2.3, 0.6};
    c.phase = {-0.8, 0.35, -1.2};
    auto reflected = points;
    for (auto& x : reflected)
        x.z() = -x.z();
    ASSERT_GT(std::abs(energy(c, points) - energy(c, reflected)), 0.1);
    check(c, points);
    check(c, reflected);
}

TEST(DihedralClass2, LaunchFiveCrossDerivatives) {
    DihedralClass2Coeff c{};
    c.type_id = 78;
    c.mbt_a = {1.3, -1.6, 0.75};
    c.mbt_r2 = 1.55;
    check(c, points);
    c.mbt_a = {};
    c.ebt_b = {1.6, -0.9, 0.48};
    c.ebt_c = {-2.7, 1.3, 0.9};
    c.ebt_r1 = 1.15;
    c.ebt_r3 = 1.83;
    check(c, points);
    c.ebt_b = c.ebt_c = {};
    c.at_d = {1.25, 2.1, -0.6};
    c.at_e = {-1.6, 0.72, 1.08};
    c.at_theta1 = 1.35;
    c.at_theta2 = 1.92;
    check(c, points);
    c.at_d = c.at_e = {};
    c.aat_m = 2.3;
    c.aat_theta1 = 1.53;
    c.aat_theta2 = 1.74;
    check(c, points);
    c.aat_m = 0;
    c.bb13_n = -3.7;
    c.bb13_r1 = 1.24;
    c.bb13_r3 = 1.61;
    check(c, points);
}

TEST(DihedralClass2, LaunchNearPlanarSignedSineFloor) {
    // At |phi|=1e-9 the reference acos rounds to zero but the out-of-plane
    // gradient retains its sign and is divided by the signed floor 1e-7.
    for (double z : {-1e-9, 1e-9}) {
        const Positions x{Vec3{0, 1, 0}, Vec3{0, 0, 0}, Vec3{1, 0, 0},
                          Vec3{1, 1, z}};
        auto frame = molecule(x);
        DihedralClass2Coeff c{};
        c.type_id = 78;
        c.k[0] = 1;
        c.phase[0] = 0.5;
        cpu::DihedralClass2 term({c});
        cpu::Context runtime;
        term.build({runtime, frame});
        term.launch({runtime, frame, 0, 0});
        EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 1 - std::cos(0.5), 1e-15);
        EXPECT_NEAR(frame.span(kAtom_fz)[0],
                    -std::sin(0.5) * std::abs(z) / 1e-7, 1e-13);
    }
}

TEST(DihedralClass2, LaunchNearlyStraightLegUsesLammpsSineFloor) {
    // At theta1=1e-9 the reference floors sin(theta1) to 1e-7.
    const Positions x{Vec3{1, 1e-9, 0}, Vec3{0, 0, 0}, Vec3{1, 0, 0},
                      Vec3{1, 0, 1}};
    auto frame = molecule(x);
    DihedralClass2Coeff c{};
    c.type_id = 78;
    c.k[0] = 1;
    cpu::DihedralClass2 term({c});
    cpu::Context runtime;
    term.build({runtime, frame});
    term.launch({runtime, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 1, 1e-15);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 1e7, 1e-8);
}
