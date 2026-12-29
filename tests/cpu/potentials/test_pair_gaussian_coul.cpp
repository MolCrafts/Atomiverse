/// @file tests/cpu/potentials/test_pair_gaussian_coul.cpp
/// @brief Unit tests of `cpu::PairGaussianCoul`
///        (cpu/potentials/pair_gaussian_coul.h), the E2 electrode pair style:
///        analytic Gaussian/point dimers, the width table, the virial
///        (`pair_virial_helpers.h`), the force/stress requests and the ghost
///        contract.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/gaussian_charge.h"
#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"

#include "cpu/potentials/ghost_charge_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

TEST(PairGaussianCoul, ConstructorRejectsNonfiniteWidths)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (double eta : {inf, -inf, std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(cpu::PairGaussianCoul(3.0, {1.0, eta}), std::invalid_argument);
    EXPECT_NO_THROW(cpu::PairGaussianCoul(3.0, {-1.0, 0.0, 1.0}));
}

namespace pot_test = atv_test::potentials;

namespace
{

cpu::Frame dimer(double r, double q0, double q1, int t0, int t1)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_charge)[0] = q0;
    f.span(kAtom_charge)[1] = q1;
    f.span(kAtom_type)[0] = t0;
    f.span(kAtom_type)[1] = t1;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(100.0);
    return f;
}

} // namespace

TEST(PairGaussianCoul, LaunchAcceptsHalfRowPointingToLowerLocalIndex)
{
    auto frame = dimer(2.5, 1.0, -1.0, 0, 0);
    cpu::PairList pairs;
    pairs.cutoff = 8.0;
    pairs.inum = 1;
    pairs.ilist = {1};
    pairs.numneigh = {0, 1};
    pairs.firstneigh = {0, 0};
    pairs.neighbors = {0};
    pairs.total_pairs = 1;
    cpu::Context context;
    context.md.pair_list = &pairs;
    cpu::PairGaussianCoul potential(8.0, {}, false);
    potential.build({context, frame});
    potential.launch({context, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergy), -units::UnitSystem::lj().coulomb_constant() / 2.5, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], units::UnitSystem::lj().coulomb_constant() / (2.5 * 2.5), 1e-12);
    potential.destroy({context, frame});
}

TEST(PairGaussianCoul, LaunchMatchesAnalyticGaussianDimer)
{
    const double r = 3.0;
    const double eta = 1.0;
    const double q0 = 1.0;
    const double q1 = 1.0;
    const double K = ATV::units::UnitSystem::lj().coulomb_constant();
    const double G = cpu::GaussianChargeKernel::greens(r, eta, eta);
    const double dG = cpu::GaussianChargeKernel::dgreens_dr(r, eta, eta);
    const double U_pair = K * q0 * q1 * G;
    const double U_self =
        cpu::GaussianChargeKernel::self_energy(K, q0, eta) + cpu::GaussianChargeKernel::self_energy(K, q1, eta);
    const double U = U_pair + U_self;
    // F_0x = (K q0 q1 dG/dr)  (r_vec along +x, F_i = (dU/dr) * r̂)
    const double F0x = K * q0 * q1 * dG;

    auto f = dimer(r, q0, q1, /*t0=*/1, /*t1=*/1);
    f.meta.get(kEnergy) = 0;
    for (int a = 0; a < 2; ++a)
        f.span(kAtom_fx)[a] = f.span(kAtom_fy)[a] = f.span(kAtom_fz)[a] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairGaussianCoul pot(20.0, /*eta_by_type=*/{0.0, eta}, true);
    pot.build({ctx, f});
    pot.launch({ctx, f, 0, 0});

    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], F0x, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -F0x, 1e-12);
    pot.destroy({ctx, f});
}

TEST(PairGaussianCoul, LaunchRecoversCoulombForPointCharges)
{
    const double r = 4.0;
    const double q0 = 0.5;
    const double q1 = -1.0;
    const double K = ATV::units::UnitSystem::lj().coulomb_constant();
    const double U = K * q0 * q1 / r;
    const double F0x = K * q0 * q1 * (-1.0 / (r * r)); // dG/dr = -1/r²

    auto f = dimer(r, q0, q1, 0, 0);
    f.meta.get(kEnergy) = 0;
    for (int a = 0; a < 2; ++a)
        f.span(kAtom_fx)[a] = f.span(kAtom_fy)[a] = f.span(kAtom_fz)[a] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    // empty eta table ⇒ all point
    cpu::PairGaussianCoul pot(20.0, {}, false);
    pot.build({ctx, f});
    pot.launch({ctx, f, 0, 0});

    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], F0x, 1e-12);
    pot.destroy({ctx, f});
}

TEST(PairGaussianCoul, LaunchMatchesGaussianPointCrossEnergy)
{
    const double r = 5.0;
    const double eta = 1.0;
    const double qg = 0.3;
    const double qp = 1.0;
    const double K = ATV::units::UnitSystem::lj().coulomb_constant();
    const double G = cpu::GaussianChargeKernel::greens(r, eta, 0.0);
    const double U = K * qg * qp * G + cpu::GaussianChargeKernel::self_energy(K, qg, eta);

    auto f = dimer(r, qg, qp, /*gauss type*/ 1, /*point type*/ 0);
    f.meta.get(kEnergy) = 0;
    for (int a = 0; a < 2; ++a)
        f.span(kAtom_fx)[a] = f.span(kAtom_fy)[a] = f.span(kAtom_fz)[a] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairGaussianCoul pot(20.0, {0.0, eta}, true);
    pot.build({ctx, f});
    pot.launch({ctx, f, 0, 0});

    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    pot.destroy({ctx, f});
}

/// A type the width table does not cover is a missing parameter, not a point
/// charge. Returning 0 for it silently reclassified an electrode site — the
/// energy, the force and the induced charge all change, and nothing says a
/// row was left out of the table. House rule: lookup tables throw.
TEST(PairGaussianCoul, LaunchThrowsOnTypeOutsideWidthTable)
{
    auto f = dimer(4.0, 1.0, -1.0, /*t0=*/0, /*t1=*/2); // type 2, table has 0..1
    f.meta.get(kEnergy) = 0;
    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairGaussianCoul pot(20.0, /*eta_by_type=*/{0.0, 1.0}, true);
    pot.build({ctx, f});
    EXPECT_THROW(pot.launch({ctx, f, 0, 0}), std::out_of_range);
    pot.destroy({ctx, f});
}

/// The documented "no table ⇒ every atom is a point charge" mode is NOT a
/// fallback — it is a stated configuration — and must keep working for any
/// type index.
TEST(PairGaussianCoul, LaunchTreatsEmptyWidthTableAsPointCharges)
{
    const double r = 4.0;
    const double q0 = 0.5;
    const double q1 = -1.0;
    const double U = ATV::units::UnitSystem::lj().coulomb_constant() * q0 * q1 / r;
    auto f = dimer(r, q0, q1, /*t0=*/7, /*t1=*/9);
    f.meta.get(kEnergy) = 0;
    cpu::Context ctx;
    const auto pairs = atv_test::potentials::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairGaussianCoul pot(20.0, {}, false);
    pot.build({ctx, f});
    EXPECT_NO_THROW(pot.launch({ctx, f, 0, 0}));
    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    pot.destroy({ctx, f});
}

// ── Virial, requests and ghost contract ──────────────────────────────────
//
// The style is a self-contained real-space Coulomb with a hard cutoff, not a
// `LongRangeParticipant`: no reciprocal partner carries any part of this
// energy, so the whole pair sum is its own virial. Its Gaussian self-energy
// depends only on η and q — it is independent of the cell, contributes nothing
// to dE/dV, and must therefore contribute nothing to the virial. It is left
// enabled here so a leak would show up as a broken identity.

namespace
{
constexpr double kEtaGauss = 0.9; // [Å⁻¹] type 0 — Gaussian electrode site
constexpr double kEtaPoint = 0.0; // type 1 — point charge
std::vector<double> gauss_eta() { return {kEtaGauss, kEtaPoint}; }
} // namespace

TEST(PairGaussianCoul, LaunchVirialMatchesPairSum)
{
    cpu::Frame f = pot_test::charged_cluster(1.0);
    cpu::PairGaussianCoul gc{pot_test::kVirialCutoff, gauss_eta()};
    const double K = units::UnitSystem::lj().coulomb_constant();
    pot_test::expect_virial_matches_pair_sum(
        gc, f, pot_test::kVirialCutoff,
        [&](int i, int j, double r2) {
            const double r = std::sqrt(r2);
            const double qi = f.span(kAtom_charge)[i];
            const double qj = f.span(kAtom_charge)[j];
            const double ei = gauss_eta()[static_cast<std::size_t>(i % 2)];
            const double ej = gauss_eta()[static_cast<std::size_t>(j % 2)];
            const double dG = cpu::GaussianChargeKernel::dgreens_dr(r, ei, ej);
            // U = K q_i q_j G(r) → −U'/r = −K q_i q_j G'(r)/r
            return -K * qi * qj * dG / r;
        },
        1.0);
}

TEST(PairGaussianCoul, LaunchVirialTraceIsMinusThreeVdEdV)
{
    pot_test::expect_virial_trace_is_minus_three_v_dedv(
        [] { return cpu::PairGaussianCoul{pot_test::kVirialCutoff, gauss_eta()}; },
        [](double l) { return pot_test::charged_cluster(l); }, 1.0);
}

TEST(PairGaussianCoul, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(cpu::PairGaussianCoul{pot_test::kVirialCutoff, gauss_eta()});
}

TEST(PairGaussianCoul, DeclareGhostsReadsChargeAtStableFreshness)
{
    const cpu::PairGaussianCoul gaussian{/*cutoff=*/9.0,
                                         /*eta_by_type=*/{1.0}};
    pot_test::expect_declares_ghost_charge_read_at_stable_freshness(gaussian);
}
