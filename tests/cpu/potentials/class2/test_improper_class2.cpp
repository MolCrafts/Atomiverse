#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "bonded_derivatives.h"

using namespace ATV;
namespace {
using Positions = std::array<Vec3, 4>;
const Positions points{Vec3{-0.7, 1.1, 0.5}, Vec3{0.1, -0.1, 0.2},
                       Vec3{1.5, 0.3, -0.5}, Vec3{1.2, 0.8, 1.2}};
const std::array<TagInt, 4> tags{91, 17, 48, 31};

cpu::Frame molecule(const Positions& x, bool exchange) {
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
    frame.add_improper(tags[exchange ? 3 : 0], tags[1], tags[2],
                       tags[exchange ? 0 : 3], 67);
    return frame;
}

double energy(const Positions& x, const ImproperClass2Coeff& c, bool exchange) {
    const auto a = x[exchange ? 3 : 0] - x[1], b = x[2] - x[1],
               d = x[exchange ? 0 : 3] - x[1];
    // Independent angles from normal and in-plane components of the leg.
    auto signed_angle = [](const Vec3& leg, const Vec3& normal) {
        return std::atan2(leg.dot(normal), leg.cross(normal).norm());
    };
    const double chi =
        (signed_angle(a, b.cross(d)) + signed_angle(b, d.cross(a))
         + signed_angle(d, a.cross(b)))
        / 3;
    auto angle = [](const Vec3& u, const Vec3& v) {
        return std::atan2(u.cross(v).norm(), u.dot(v));
    };
    const double abc = angle(a, b) - c.aa_theta1,
                 abd = angle(a, d) - c.aa_theta2,
                 cbd = angle(b, d) - c.aa_theta3;
    return c.k * std::pow(chi - c.chi0, 2) + c.aa_k1 * abc * cbd
           + c.aa_k2 * abc * abd + c.aa_k3 * abd * cbd;
}

void check(const ImproperClass2Coeff& c) {
    EXPECT_GT(std::abs(energy(points, c, true) - energy(points, c, false)),
              1e-3);
    for (bool exchange : {false, true}) {
        auto frame = molecule(points, exchange);
        cpu::ImproperClass2 term({c});
        test::check_derivatives(
            frame, term, kEnergyImproper, points,
            [&](const Positions& x) { return energy(x, c, exchange); });
    }
}
} // namespace

TEST(ImproperClass2, LaunchWilsonAverage) {
    check({67, 3.8, -0.34, 0, 0, 0, 0, 0, 0});
}

TEST(ImproperClass2, LaunchAngleAngleOnly) {
    check({67, 0, 0.45, -1.7, 3.1, 0.85, 1.6, 1.8, 2.1});
}

TEST(ImproperClass2, LaunchCollinearActiveLegsNameTuple) {
    auto x = points;
    x[0] = Vec3{1, 0, 0};
    x[1] = Vec3{0, 0, 0};
    x[2] = Vec3{-1, 0, 0};
    auto frame = molecule(x, true);
    cpu::Context runtime;
    for (const ImproperClass2Coeff c :
         {ImproperClass2Coeff{67, 2, 0, 0, 0, 0, 0, 0, 0},
          ImproperClass2Coeff{67, 0, 0, 1, 2, 3, 1, 2, 3}}) {
        cpu::ImproperClass2 term({c});
        term.build({runtime, frame});
        try {
            term.launch({runtime, frame, 0, 0});
            FAIL() << "expected a singular-angle error";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string(error.what())
                          .find("improper/class2: nonfinite energy at ordered "
                                "atom tags [31, 17, 48, 91], type ID 67"),
                      std::string::npos);
        }
    }
}
