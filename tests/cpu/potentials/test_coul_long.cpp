/// @file tests/cpu/potentials/test_coul_long.cpp
/// @brief Unit tests of the real-space Ewald Coulomb `cpu::CoulLong`
///        (cpu/potentials/coul_long.h): analytic erfc energy and force with
///        special weights, the Ewald compensation of an excluded pair, the
///        ghost contract and the force/stress requests.
#include <gtest/gtest.h>

#include <cmath>
#include <initializer_list>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"

#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

namespace {

cpu::Frame two_charge_14() {
    // A-B-C-D; charges on A and D so the only Coulomb pair is 1-4.
    cpu::Frame f(4);
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_x)[i] = 1.2 * i;
        f.span(kAtom_y)[i] = 0;
        f.span(kAtom_z)[i] = 0;
        f.span(kAtom_mass)[i] = 12.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_charge)[i] = 0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[3] = -1.0;
    f.box = cpu::Box::cubic(40.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 4);
    f.add_bond(0, 1, 0);
    f.add_bond(1, 2, 0);
    f.add_bond(2, 3, 0);
    f.build_special_list();
    return f;
}

double run_coul(cpu::Frame& f, cpu::md::PairList& pairs, double s14,
                double alpha = 0.3) {
    f.meta.get(kEnergy) = 0;
    f.meta.get(kEnergyPair) = 0;
    for (int i = 0; i < f.nlocal(); ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::CoulLong coul(alpha, /*cutoff=*/20.0);
    coul.set_special_bonds(0.0, 0.0, s14);
    coul.build({ctx, f});
    coul.launch({ctx, f, 0, 0, true, false});
    coul.destroy({ctx, f});
    return f.meta.get(kEnergy);
}

} // namespace

TEST(CoulLong, LaunchKeepsEwaldCompensationForExcludedBondedPair) {
    // Bonded 1-2 pair only.
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 1.5;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = -1.0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 0;
    f.span(kAtom_tag)[1] = 1;
    f.box = cpu::Box::cubic(20.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    f.add_bond(0, 1, 0);
    f.build_special_list();

    cpu::md::PairList pairs;
    pairs.inum = 2;
    pairs.ilist = {0, 1};
    pairs.numneigh = {1, 0};
    pairs.firstneigh = {0, 1};
    pairs.neighbors = {1};
    pairs.total_pairs = 1;
    pairs.version = 1;

    f.meta.get(kEnergy) = 0;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::CoulLong coul(0.3, 10.0);
    coul.set_special_bonds(0.0, 0.0, 0.5);
    coul.build({ctx, f});
    coul.launch({ctx, f, 0, 0});
    coul.destroy({ctx, f});
    // Excluded (f=0) bonded pair still owes the Ewald compensation:
    // e = pref·erfc - pref = -pref·erf(αr), pref = C·q1·q2/r.
    const double pref =
        ATV::units::UnitSystem::lj().coulomb_constant() * (1.0) * (-1.0) / 1.5;
    const double e_ref = -pref * std::erf(0.3 * 1.5);
    EXPECT_NEAR(f.meta.get(kEnergy), e_ref, 1e-10 * std::abs(e_ref));
}

TEST(CoulLong, LaunchMatchesAnalyticErfcWithScaledOneFourPair) {
    // The 1-4 pair (r ≈ 3.6) at x = αr from 0.18 to 4.3, one point in each
    // erfc interval of the batched evaluation (`ewald_erfc.h`): energy and
    // force are qq·erfc(αr)/r and its derivative to rounding, a scaled pair
    // minus (1-f)·qq/r and its force. Reference in long double; the bound
    // is relative to the larger term, since the two cancel near x ≈ 1.
    for (double alpha : {0.05, 0.1, 0.3, 0.6, 1.2})
        for (double s14 : {1.0, 0.5}) {
            auto f = two_charge_14();
            auto pairs = pot_test::only_14();
            const long double r =
                f.span(kAtom_x)[3]
                - static_cast<long double>(f.span(kAtom_x)[0]);
            const double e = run_coul(f, pairs, s14, alpha);
            const long double x = static_cast<long double>(alpha) * r;
            const long double qq =
                ATV::units::UnitSystem::lj().coulomb_constant() * (1.0)
                * (-1.0);
            const long double e_erfc = qq * erfcl(x) / r;
            const long double e_plain = (1.0L - s14) * qq / r;
            // Force on atom 0 is fpair·(x₀ − x₃) = −fpair·r.
            const long double f_erfc =
                -qq
                * (erfcl(x)
                   + 1.1283791670955125738961589031L * x * expl(-x * x))
                / (r * r);
            const long double f_plain = -e_plain / r;
            const double e_ref = static_cast<double>(e_erfc - e_plain);
            const double f_ref = static_cast<double>(f_erfc - f_plain);
            const double e_tol =
                4e-15 * static_cast<double>(fabsl(e_erfc) + fabsl(e_plain));
            const double f_tol =
                4e-15 * static_cast<double>(fabsl(f_erfc) + fabsl(f_plain));
            EXPECT_NEAR(e, e_ref, e_tol) << "alpha=" << alpha << " s14=" << s14;
            EXPECT_NEAR(f.span(kAtom_fx)[0], f_ref, f_tol)
                << "alpha=" << alpha << " s14=" << s14;
            EXPECT_NEAR(f.span(kAtom_fx)[3], -f_ref, f_tol)
                << "alpha=" << alpha << " s14=" << s14;
        }
}

/// Real-space Coulomb reads the neighbour charge — but a fixed charge does
/// not change while a ghost lives, so `stable` is the honest guarantee and
/// it costs one send per rebuild instead of one per step.
TEST(CoulLong, DeclareGhostsReadsChargeAtStableFreshness) {
    const cpu::CoulLong coul{/*alpha=*/0.25, /*cutoff=*/9.0};
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(coul);
    GhostContract c;
    c.declare(coul.declare_ghosts());
    EXPECT_FALSE(c.contains("vx"));
}

TEST(CoulLong, LaunchAppliesForceAndStressRequestsIndependently) {
    pot_test::expect_force_and_stress_requests_independent(
        cpu::CoulLong{0.3, pot_test::kVirialCutoff});
}

TEST(CoulLong, AsNeighborConsumerReportsRealSpaceCutoff) {
    // CoulLong previously joined the missing-NL gate without
    // forwarding its cutoff — halo sizing silently skipped it. Under the
    // protocol it must report its real-space ctor cutoff [Å] (deliberate
    // behavior delta of arch-refactor-03-neighbor).
    constexpr double kAlpha = 0.3;       // Ewald splitting [1/Å]
    constexpr double kCoulCutoff = 10.0; // real-space cutoff [Å]
    cpu::CoulLong coul(kAlpha, kCoulCutoff);
    const cpu::NeighborConsumer* nc = coul.as_neighbor_consumer();
    ASSERT_NE(nc, nullptr)
        << "CoulLong must opt into NeighborConsumer (cutoff report fix)";
    EXPECT_EQ(nc->neighbor_cutoff(), AccReal(kCoulCutoff));
}

TEST(CoulLong, LongRangeContractIsRealSpaceWithConstructorAlphaAndCutoff) {
    constexpr double kAlpha = 0.3;
    constexpr double kCoulCutoff = 10.0;
    cpu::CoulLong coul(kAlpha, kCoulCutoff);
    const auto* participant = coul.as_long_range_participant();
    ASSERT_NE(participant, nullptr);
    const auto contract = participant->long_range_contract();
    EXPECT_EQ(contract.role, cpu::LongRangeRole::RealSpace);
    EXPECT_DOUBLE_EQ(contract.alpha, kAlpha);
    EXPECT_DOUBLE_EQ(contract.real_cutoff, kCoulCutoff);
}

TEST(CoulLong, AddCurvatureSubtractsBareHessianWithoutChangingLaplacian) {
    auto f = two_charge_14();
    auto pairs = pot_test::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    const double r = f.span(kAtom_x)[3];
    double ux[4]{1}, zero[4]{};
    double hx[4]{}, hy[4]{}, hz[4]{}, lap[4]{}, gx[4]{}, gy[4]{}, gz[4]{};
    const cpu::CurvatureRows rows{4,  ux,  zero, zero, hx, hy,
                                  hz, lap, gx,   gy,   gz};
    for (double weight : {1.0, 0.25}) {
        cpu::CoulLong pair(0.3, 20.0);
        pair.set_special_bonds(1, 1, weight);
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        pair.add_curvature({ctx, f, 0, 0}, rows);
        pair.destroy({ctx, f});
        if (weight == 1) {
            // Curvature is additive. Subtract the ordinary result in place.
            hx[0] *= -1;
            lap[0] *= -1;
            gx[0] *= -1;
        }
    }
    // For opposite unit charges the correction is +0.75/r.
    EXPECT_NEAR(hx[0], 1.5 / (r * r * r), 1e-12);
    EXPECT_NEAR(lap[0], 0, 1e-12);
    EXPECT_NEAR(gx[0], 0, 1e-12);
}
