/// @file tests/cpu/potentials/test_dihedral_charmm.cpp
/// @brief Unit tests of `cpu::DihedralCharmm` (cpu/potentials/dihedral_charmm.h):
///        closed-form energy, parameter validation, force balance and the
///        finite-difference force check shared with the other bonded styles
///        (`bonded_fd_helpers.h`), and the rRESPA level it shares with the pair.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/respa.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"

#include "cpu/potentials/bonded_fd_helpers.h"

using namespace ATV;

namespace {

/// Orthogonal-bond geometry: φ = π/2 exactly.
/// r1=(0,0,0), r2=(1,0,0), r3=(1,1,0), r4=(1,1,1).
cpu::Frame make_right_angle_dihedral() {
    cpu::Frame frame(4);
    frame.span(ATV::kAtom_x)[0] = 0.0;
    frame.span(ATV::kAtom_y)[0] = 0.0;
    frame.span(ATV::kAtom_z)[0] = 0.0;
    frame.span(ATV::kAtom_x)[1] = 1.0;
    frame.span(ATV::kAtom_y)[1] = 0.0;
    frame.span(ATV::kAtom_z)[1] = 0.0;
    frame.span(ATV::kAtom_x)[2] = 1.0;
    frame.span(ATV::kAtom_y)[2] = 1.0;
    frame.span(ATV::kAtom_z)[2] = 0.0;
    frame.span(ATV::kAtom_x)[3] = 1.0;
    frame.span(ATV::kAtom_y)[3] = 1.0;
    frame.span(ATV::kAtom_z)[3] = 1.0;
    for (int i = 0; i < 4; ++i) {
        frame.span(ATV::kAtom_mass)[i] = 12.0;
        frame.span(ATV::kAtom_type)[i] = 0;
    }
    frame.box = cpu::Box::cubic(40.0);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_dihedral(0, 1, 2, 3, 0);
    return frame;
}

double eval_energy(cpu::Frame frame, cpu::DihedralCharmm& pot) {
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_fx)[i] = 0;
        frame.span(ATV::kAtom_fy)[i] = 0;
        frame.span(ATV::kAtom_fz)[i] = 0;
    }
    frame.meta.get(ATV::kEnergy) = 0;
    frame.meta.get(ATV::kEnergyDihedral) = 0;
    cpu::Context ctx;
    pot.build({ctx, frame});
    pot.launch({ctx, frame, 0, 0});
    pot.destroy({ctx, frame});
    return frame.meta.get(ATV::kEnergy);
}

} // namespace

TEST(DihedralCharmm, LaunchMatchesClosedFormEnergyAtRightAngle) {
    // φ = π/2. V = K (1 + cos(n φ − δ)).
    // n=1, δ=0 → V = K (1 + cos(π/2)) = K
    // n=2, δ=0 → V = K (1 + cos(π)) = 0
    // n=1, δ=π → V = K (1 + cos(π/2 − π)) = K (1 + cos(−π/2)) = K
    constexpr double K = 0.25;
    auto f1 = make_right_angle_dihedral();
    cpu::DihedralCharmm p1({K}, {1}, {0.0});
    EXPECT_NEAR(eval_energy(f1, p1), K, 1e-12);

    auto f2 = make_right_angle_dihedral();
    cpu::DihedralCharmm p2({K}, {2}, {0.0});
    EXPECT_NEAR(eval_energy(f2, p2), 0.0, 1e-12);

    auto f3 = make_right_angle_dihedral();
    cpu::DihedralCharmm p3({K}, {1}, {M_PI});
    EXPECT_NEAR(eval_energy(f3, p3), K, 1e-12);
}

TEST(DihedralCharmm, ConstructorRejectsBadParams) {
    EXPECT_THROW(cpu::DihedralCharmm({}, {1}, {0.0}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralCharmm({1.0}, {0}, {0.0}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralCharmm({1.0}, {1, 2}, {0.0}),
                 std::invalid_argument);
}

TEST(DihedralCharmm, LaunchForcesSumToZero) {
    auto frame = make_right_angle_dihedral();
    // Displace atom 4 slightly so forces are non-zero.
    frame.span(ATV::kAtom_x)[3] = 1.2;
    frame.span(ATV::kAtom_y)[3] = 0.8;
    frame.span(ATV::kAtom_z)[3] = 0.9;

    cpu::DihedralCharmm pot({0.3}, {3}, {0.4});
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(ATV::kAtom_fx)[i] = 0;
        frame.span(ATV::kAtom_fy)[i] = 0;
        frame.span(ATV::kAtom_fz)[i] = 0;
    }
    frame.meta.get(ATV::kEnergy) = 0;
    cpu::Context ctx;
    pot.build({ctx, frame});
    pot.launch({ctx, frame, 0, 0});
    pot.destroy({ctx, frame});

    double fx = 0, fy = 0, fz = 0;
    for (int i = 0; i < frame.nlocal(); ++i) {
        fx += frame.span(ATV::kAtom_fx)[i];
        fy += frame.span(ATV::kAtom_fy)[i];
        fz += frame.span(ATV::kAtom_fz)[i];
    }
    EXPECT_NEAR(fx, 0.0, 1e-10);
    EXPECT_NEAR(fy, 0.0, 1e-10);
    EXPECT_NEAR(fz, 0.0, 1e-10);
    EXPECT_GT(std::abs(frame.meta.get(ATV::kEnergy)), 1e-12);
}

TEST(DihedralCharmm, LaunchForceMatchesEnergyGradient) {
    // K=0.2 eV, n=2, delta=0 — non-zero gradient on the perturbed butane.
    atv_test::potentials::expect_force_matches_energy_gradient(
        "cpu::DihedralCharmm",
        [] { return cpu::DihedralCharmm({0.2}, {2}, {0.0}); }, 1e-6);
    atv_test::potentials::expect_force_matches_energy_gradient(
        "cpu::DihedralCharmm phase=pi",
        [] { return cpu::DihedralCharmm({0.15}, {1}, {3.141592653589793}); },
        1e-6);
}

TEST(DihedralCharmm, ProfileCategoryIsBond) {
    EXPECT_EQ(cpu::DihedralCharmm({0.2}, {2}, {0.0}).profile_category(),
              ProfileCategory::bond);
}

TEST(DihedralCharmm, ConstructorRejectsMalformedEndpointParameters) {
    auto check = [](std::vector<double> weights,
                    std::vector<LJTypeCoeff> rows) {
        EXPECT_THROW(cpu::DihedralCharmm({0}, {1}, {0}, weights, rows),
                     std::invalid_argument);
    };
    for (double w : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()})
        check({w}, {{0, 0, 1, 1}});
    check({}, {{0, 0, 1, 1}});
    check({1}, {});
    check({1}, {{0, 0, 1, 1, 3}});
    check({1}, {{0, 1, 1, 1}, {1, 0, 1, 1}});
    check({1}, {{-1, 0, 1, 1}});
    check({1}, {{0, 0, 1, INFINITY}});
}

TEST(DihedralCharmm, LaunchAddsPairBeyondHalfBoxEvenWhenAngleIsSingular) {
    auto f = make_right_angle_dihedral();
    f.box = cpu::Box::cubic(10);
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_x)[i] = (9 + 2 * i) % 10;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_charge)[i] = 1;
        if (i)
            f.add_bond(i - 1, i, 0);
    }
    f.build_special_list();
    cpu::Context ctx;
    cpu::DihedralCharmm term({0}, {1}, {0}, {0.5}, {{0, 0, 0, 1}});
    term.build({ctx, f});
    term.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergyPair), 1. / 12, 1e-12);
    EXPECT_NEAR(f.meta.get(kEnergy), 1. / 12, 1e-12);
    EXPECT_EQ(f.meta.get(kEnergyDihedral), 0);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -1. / 72, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[3], 1. / 72, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[0], 1. / 12, 1e-12);
    term.destroy({ctx, f});
}

TEST(DihedralCharmm, BuildRequiresTheRespaLevelOfThePair) {
    auto frame = make_right_angle_dihedral();
    cpu::DihedralCharmm term({1}, {1}, {0});
    cpu::Context ctx;
    // The default schedule puts the dihedral with the bonds, inside the pair.
    ATV::md::Respa schedule({4});
    ctx.md.respa = &schedule;
    EXPECT_THROW(term.build({ctx, frame}), std::invalid_argument);
    schedule.set_level(ATV::md::RespaTerm::dihedral, 2);
    EXPECT_NO_THROW(term.build({ctx, frame}));
    term.destroy({ctx, frame});
}
