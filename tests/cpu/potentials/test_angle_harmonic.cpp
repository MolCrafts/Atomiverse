/// @file tests/cpu/potentials/test_angle_harmonic.cpp
/// @brief Unit tests of `cpu::AngleHarmonic` (cpu/potentials/angle_harmonic.h):
///        closed-form energy of one bent angle and the finite-difference
///        force check shared with the other bonded styles
///        (`bonded_fd_helpers.h`) and the per-term energy bookkeeping
///        (`energy_term_helpers.h`).

#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"

#include "cpu/potentials/alkane_chain_helpers.h"
#include "cpu/potentials/bonded_fd_helpers.h"
#include "cpu/potentials/energy_term_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

TEST(AngleHarmonic, LaunchEnergyMatchesClosedFormForBentAngle) {
    // Lift atom 1 by a small h along z (out of the chain plane), compute the
    // resulting Δθ from the new geometry directly and compare V_angle
    // against K * (Δθ)^2.
    const double h = 0.02; // Å
    cpu::Frame fresh = pot_test::make_all_trans_alkane(20, 50.0);
    fresh.span(kAtom_z)[1] += h;

    // Compute new angle at vertex 1 from atoms 0, 1, 2 directly.
    auto angle_at = [](const cpu::Frame& f, int i, int j, int k) {
        double rij[3] = {f.span(kAtom_x)[i] - f.span(kAtom_x)[j],
                         f.span(kAtom_y)[i] - f.span(kAtom_y)[j],
                         f.span(kAtom_z)[i] - f.span(kAtom_z)[j]};
        double rkj[3] = {f.span(kAtom_x)[k] - f.span(kAtom_x)[j],
                         f.span(kAtom_y)[k] - f.span(kAtom_y)[j],
                         f.span(kAtom_z)[k] - f.span(kAtom_z)[j]};
        const double dot = rij[0] * rkj[0] + rij[1] * rkj[1] + rij[2] * rkj[2];
        const double mij =
            std::sqrt(rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]);
        const double mkj =
            std::sqrt(rkj[0] * rkj[0] + rkj[1] * rkj[1] + rkj[2] * rkj[2]);
        double c = dot / (mij * mkj);
        if (c > 1.0)
            c = 1.0;
        if (c < -1.0)
            c = -1.0;
        return std::acos(c);
    };
    const double theta_new = angle_at(fresh, 0, 1, 2);
    const double dtheta = theta_new - pot_test::kAlkaneAngleTheta0;

    cpu::Context ctx;
    cpu::BuildContext bctx{ctx, fresh};
    cpu::LaunchContext lctx{ctx, fresh, 0, 0};
    cpu::AngleHarmonic angle_only({pot_test::alkane_angle_K_eV()},
                                  {pot_test::kAlkaneAngleTheta0});
    angle_only.build(bctx);

    // Isolate the (0,1,2) angle in the per-atom topology the kernel reads:
    // the chain wires every angle, and lifting atom 1 perturbs both (0,1,2)
    // and (1,2,3). Clear all per-atom angles, then add only (0,1,2).
    for (int i = 0; i < fresh.nlocal(); ++i)
        fresh.span(kAtom_num_angle)[i] = 0;
    fresh.clear_tag_index();
    fresh.rebuild_tag_index(0, fresh.nlocal());
    fresh.add_angle(0, 1, 2, 0);
    fresh.build_special_list();

    fresh.meta.get(kEnergy) = 0;
    angle_only.launch(lctx);
    angle_only.destroy({ctx, fresh});

    const double v_expected = pot_test::alkane_angle_K_eV() * dtheta * dtheta;
    EXPECT_NEAR(fresh.meta.get(kEnergy), v_expected, 1e-9)
        << "one angle bent by " << dtheta
        << " rad should give K*Δθ² = " << v_expected;
}

TEST(AngleHarmonic, LaunchForceMatchesEnergyGradient) {
    pot_test::expect_force_matches_energy_gradient(
        "cpu::AngleHarmonic",
        [] { return cpu::AngleHarmonic({1.0}, {2.0}); }, // K=1, theta0=2 rad
        1e-6);
}

TEST(AngleHarmonic, LaunchBooksEnergyToItsOwnTerm) {
    // Constants of the MSU-PE Dreiding-UA set-up, chosen so the style returns
    // a non-trivial energy on the off-equilibrium fragment.
    cpu::AngleHarmonic c{{60.0 / 23.060547830619026 * 0.5},
                         {109.5 * M_PI / 180.0}};
    pot_test::expect_energy_booked_to_term(c, kEnergyAngle);
}

TEST(AngleHarmonic, ProfileCategoryIsBond) {
    EXPECT_EQ(cpu::AngleHarmonic({1.0}, {2.0}).profile_category(),
              ProfileCategory::bond);
}

TEST(AngleHarmonic, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(cpu::AngleHarmonic({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleHarmonic({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleHarmonic({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleHarmonic({1}, {INFINITY}), std::invalid_argument);
}

TEST(AngleHarmonic, LaunchRejectsOutOfRangeTypes) {
    auto f = pot_test::make_all_trans_alkane(3, 20);
    cpu::Context ctx;
    cpu::AngleHarmonic angle({1}, {2});
    angle.build({ctx, f});
    for (int type : {-1, 1}) {
        f.span(kAtom_angle_type)(1, 0) = type;
        EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
    }
}

TEST(AngleHarmonic, LaunchRegularizesNearlyStraightBend) {
    auto f = pot_test::make_all_trans_alkane(3, 20);
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_x)[i] = i;
        f.span(kAtom_y)[i] = i == 2 ? 0.0005 : 0;
        f.span(kAtom_fy)[i] = 0;
    }
    cpu::Context ctx;
    cpu::AngleHarmonic angle({1}, {2});
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0});
    // Unit left leg. The transverse force is 2 delta sin(theta) / 0.001.
    const double tilt = std::atan(double(f.span(kAtom_y)[2]));
    const double delta = units::pi - tilt - 2;
    EXPECT_NEAR(f.span(kAtom_fy)[0], 2 * delta * std::sin(tilt) / 0.001, 1e-10);
    EXPECT_NEAR(f.meta.get(kEnergyAngle), delta * delta, 1e-10);
}

TEST(AngleHarmonic, LaunchRejectsCountsOutsideFrameSlots) {
    auto f = pot_test::make_all_trans_alkane(3, 20);
    cpu::Context ctx;
    cpu::AngleHarmonic angle({1}, {2});
    angle.build({ctx, f});
    f.span(kAtom_num_angle)[1] = f.meta.get(kAnglePerAtom) + 1;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}
