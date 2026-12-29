/// @file tests/cpu/potentials/test_pair_lj_soft.cpp
/// @brief Unit tests of `cpu::PairLJSoft` (cpu/potentials/pair_lj_soft.h):
///        name and defaults, the λ = 1 / λ = 0 limits, the closed form near
///        contact, the finite-difference force, ∂U/∂λ and its fixed-geometry
///        Kirkwood TI identity, and the force/stress requests.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include "cpu/neighbor/all_pairs_list.h"

#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

namespace
{

cpu::Frame dimer(double r)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

void zero_ef(cpu::Frame& f)
{
    f.meta.get(kEnergy) = 0;
    f.meta.get(kEnergyPair) = 0;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
}

double soft_energy_closed(double eps, double sigma, double rc, double r, double lam, double alpha, double p)
{
    const double sigma6 = std::pow(sigma, 6);
    const double r_lam = std::pow(alpha * sigma6 * std::pow(1.0 - lam, p) + std::pow(r, 6), 1.0 / 6.0);
    const double sr = sigma / r_lam;
    const double sr6 = std::pow(sr, 6);
    const double sr12 = sr6 * sr6;
    const double vlj = 4.0 * eps * (sr12 - sr6);
    const double src = sigma / rc;
    const double src6 = std::pow(src, 6);
    const double vshift = 4.0 * eps * (src6 * src6 - src6);
    return lam * (vlj - vshift);
}

/// Energy of the λ-dependent dimer of the TI tests at `lam`.
double energy_at_lambda(double lam, cpu::Frame f, cpu::PairList& pairs)
{
    f.meta.get(kEnergy) = 0;
    f.meta.get(kEnergyPair) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJSoft soft(0.5, 3.0, 8.0, 0.5, 1.0);
    soft.set_lambda(lam);
    soft.build({ctx, f});
    soft.launch({ctx, f, 0, 0});
    soft.destroy({ctx, f});
    return f.meta.get(kEnergy);
}

} // namespace

TEST(PairLJSoft, NameIsLjSoft)
{
    cpu::PairLJSoft soft(0.5, 3.0, 8.0);
    EXPECT_EQ(soft.name(), "lj/soft");
}

TEST(PairLJSoft, ConstructorDefaultsLambdaToOne)
{
    cpu::PairLJSoft soft(0.5, 3.0, 8.0);
    EXPECT_DOUBLE_EQ(soft.lambda(), 1.0);
}

TEST(PairLJSoft, SetLambdaRejectsValuesOutsideItsRange)
{
    cpu::PairLJSoft soft(0.5, 3.0, 8.0);
    for (double bad : {-0.01, 1.01, std::nan("")})
        EXPECT_THROW(soft.set_lambda(bad), std::invalid_argument);
    EXPECT_DOUBLE_EQ(soft.lambda(), 1.0);
    // dU/dλ diverges at λ = 1 when p < 1.
    cpu::PairLJSoft shallow(0.5, 3.0, 8.0, 0.5, 0.5);
    EXPECT_THROW(shallow.set_lambda(1.0), std::invalid_argument);
}

TEST(PairLJSoft, PairCutoffReturnsConstructorCutoff)
{
    cpu::PairLJSoft soft(0.5, 3.0, 8.0);
    EXPECT_DOUBLE_EQ(soft.pair_cutoff(), 8.0);
}

TEST(PairLJSoft, LaunchAtLambdaOneMatchesPairLJCut)
{
    const double eps = 0.5;
    const double sigma = 3.0;
    const double rc = 8.0;
    const double r = sigma;
    auto pairs = atv_test::all_pairs_half(2);

    cpu::Frame f_hard = dimer(r);
    cpu::Frame f_soft = dimer(r);
    zero_ef(f_hard);
    zero_ef(f_soft);

    cpu::Context ctx;
    ctx.md.pair_list = &pairs;

    cpu::PairLJCut hard(eps, sigma, rc);
    hard.build({ctx, f_hard});
    hard.launch({ctx, f_hard, 0, 0});
    hard.destroy({ctx, f_hard});

    cpu::PairLJSoft soft(eps, sigma, rc);
    soft.set_lambda(1.0);
    soft.build({ctx, f_soft});
    soft.launch({ctx, f_soft, 0, 0});
    soft.destroy({ctx, f_soft});

    EXPECT_NEAR(f_soft.meta.get(kEnergy), f_hard.meta.get(kEnergy), 1e-12);
    EXPECT_NEAR(f_soft.span(kAtom_fx)[0], f_hard.span(kAtom_fx)[0], 1e-12);
    EXPECT_NEAR(f_soft.span(kAtom_fx)[1], f_hard.span(kAtom_fx)[1], 1e-12);
}

TEST(PairLJSoft, LaunchGivesFiniteClosedFormEnergyNearContact)
{
    const double eps = 0.5;
    const double sigma = 3.0;
    const double rc = 8.0;
    const double r = 1e-8;
    const double lam = 0.5;
    const double alpha = 0.5;
    const double p = 1.0;
    auto pairs = atv_test::all_pairs_half(2);
    auto f = dimer(r);
    zero_ef(f);

    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJSoft soft(eps, sigma, rc, alpha, p);
    soft.set_lambda(lam);
    soft.build({ctx, f});
    soft.launch({ctx, f, 0, 0});
    soft.destroy({ctx, f});

    const double E = f.meta.get(kEnergy);
    EXPECT_TRUE(std::isfinite(E));
    const double E_ref = soft_energy_closed(eps, sigma, rc, r, lam, alpha, p);
    EXPECT_NEAR(E, E_ref, 1e-10);
}

TEST(PairLJSoft, LaunchAtLambdaZeroGivesZeroEnergyAndForce)
{
    const double eps = 0.5;
    const double sigma = 3.0;
    const double rc = 8.0;
    const double r = 3.0;
    auto pairs = atv_test::all_pairs_half(2);
    auto f = dimer(r);
    zero_ef(f);

    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJSoft soft(eps, sigma, rc);
    soft.set_lambda(0.0);
    soft.build({ctx, f});
    soft.launch({ctx, f, 0, 0});
    soft.destroy({ctx, f});

    EXPECT_NEAR(f.meta.get(kEnergy), 0.0, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 0.0, 1e-14);
    EXPECT_NEAR(f.span(kAtom_fx)[1], 0.0, 1e-14);
}

TEST(PairLJSoft, LaunchForceMatchesFiniteDifference)
{
    const double eps = 0.5;
    const double sigma = 3.0;
    const double rc = 8.0;
    const double r0 = sigma;
    const double lam = 0.5;
    const double alpha = 0.5;
    const double p = 1.0;
    const double h = 1e-5;
    auto pairs = atv_test::all_pairs_half(2);

    auto energy_at = [&](double r) {
        auto f = dimer(r);
        zero_ef(f);
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        cpu::PairLJSoft soft(eps, sigma, rc, alpha, p);
        soft.set_lambda(lam);
        soft.build({ctx, f});
        soft.launch({ctx, f, 0, 0});
        soft.destroy({ctx, f});
        return f.meta.get(kEnergy);
    };

    auto f = dimer(r0);
    zero_ef(f);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJSoft soft(eps, sigma, rc, alpha, p);
    soft.set_lambda(lam);
    soft.build({ctx, f});
    soft.launch({ctx, f, 0, 0});
    soft.destroy({ctx, f});

    // Move atom 1 along +x by central difference of total energy.
    // F_x on atom 1 ≈ −dE/dx1; atom 0 is fixed at origin.
    const double e_p = energy_at(r0 + h);
    const double e_m = energy_at(r0 - h);
    const double f_fd = -(e_p - e_m) / (2.0 * h);
    EXPECT_NEAR(f.span(kAtom_fx)[1], f_fd, 1e-6);
    EXPECT_NEAR(f.span(kAtom_fx)[0] + f.span(kAtom_fx)[1], 0.0, 1e-12);
}

// ── ∂U/∂λ (fixed-geometry Kirkwood TI) ──────────────────────────────────

TEST(PairLJSoft, DUDlambdaMatchesFiniteDifference)
{
    auto pairs = atv_test::all_pairs_half(2);
    auto f = dimer(3.0);
    f.meta.get(kEnergy) = 0;
    f.meta.get(kEnergyPair) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJSoft soft(0.5, 3.0, 8.0, 0.5, 1.0);
    soft.set_lambda(0.5);
    soft.build({ctx, f});
    soft.launch({ctx, f, 0, 0});
    const double dU = soft.dU_dlambda();
    soft.destroy({ctx, f});

    const double h = 1e-6;
    const double fd =
        (energy_at_lambda(0.5 + h, dimer(3.0), pairs) - energy_at_lambda(0.5 - h, dimer(3.0), pairs)) / (2.0 * h);
    EXPECT_NEAR(dU, fd, 1e-6 * std::max(1.0, std::fabs(fd)));
}

TEST(PairLJSoft, DUDlambdaIntegratesToEnergyDifference)
{
    auto pairs = atv_test::all_pairs_half(2);
    const double U0 = energy_at_lambda(0.0, dimer(3.0), pairs);
    const double U1 = energy_at_lambda(1.0, dimer(3.0), pairs);
    // Composite trapezoid with dense λ grid (Beutler ∂U/∂λ is smooth on (0,1]).
    const int N = 400;
    double integral = 0;
    for (int i = 0; i <= N; ++i)
    {
        const double lam = static_cast<double>(i) / N;
        auto f = dimer(3.0);
        f.meta.get(kEnergy) = 0;
        f.meta.get(kEnergyPair) = 0;
        for (int a = 0; a < 2; ++a)
            f.span(kAtom_fx)[a] = f.span(kAtom_fy)[a] = f.span(kAtom_fz)[a] = 0;
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        cpu::PairLJSoft soft(0.5, 3.0, 8.0, 0.5, 1.0);
        soft.set_lambda(lam);
        soft.build({ctx, f});
        soft.launch({ctx, f, 0, 0});
        const double w = (i == 0 || i == N) ? 0.5 : 1.0;
        integral += w * soft.dU_dlambda();
        soft.destroy({ctx, f});
    }
    integral *= 1.0 / N;
    EXPECT_NEAR(integral, U1 - U0, 1e-5);
}

TEST(PairLJSoft, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(cpu::PairLJSoft{0.01, 1.0, pot_test::kVirialCutoff});
}

TEST(PairLJSoft, DeclareGhostsIncludesGroupsOnlyForCrossCoupling)
{
    const cpu::PairLJSoft soft(1, 1, 3, 0.5, 1, true);
    EXPECT_TRUE(soft.cross_only());
    EXPECT_TRUE(soft.requires_full_frame());
    GhostContract contract;
    contract.declare(soft.declare_ghosts());
    ASSERT_TRUE(contract.contains("group_mask"));
    EXPECT_EQ(contract.find("group_mask")->access, GhostAccess::read);
    EXPECT_EQ(contract.find("group_mask")->freshness, Freshness::stable);

    const cpu::PairLJSoft all(1, 1, 3);
    GhostContract ordinary;
    ordinary.declare(all.declare_ghosts());
    EXPECT_FALSE(ordinary.contains("group_mask"));
    EXPECT_FALSE(all.requires_full_frame());
}

TEST(PairLJSoft, BuildRequiresRegisteredHalfList)
{
    auto frame = dimer(1);
    cpu::Context ctx;
    cpu::PairLJSoft soft(1, 1, 3);
    EXPECT_THROW(soft.build({ctx, frame}), std::runtime_error);
}

TEST(PairLJSoft, LaunchRequiresCutoffCoverage)
{
    auto frame = dimer(1);
    cpu::Context ctx;
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 2.9;
    ctx.md.pair_list = &list;
    cpu::PairLJSoft soft(1, 1, 3);
    soft.build({ctx, frame});
    EXPECT_THROW(soft.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST(PairLJSoft, InvalidateInputsRejectsChangedGroupLabels)
{
    auto frame = dimer(1);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate, kDynamicFieldId});
    frame.span(cpu::kAtomGroupMask)[0] = 1;
    frame.span(cpu::kAtomGroupMask)[1] = 2;
    cpu::Context ctx;
    auto list = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &list;
    cpu::PairLJSoft soft(1, 1, 3, 0.5, 1, true);
    soft.build({ctx, frame});
    frame.span(cpu::kAtomGroupMask)[1] = 3;
    EXPECT_THROW(soft.invalidate_inputs(InputChange::Identity, {ctx, frame}), std::invalid_argument);
    frame.block("atoms").restride("group_mask", 2);
    EXPECT_THROW(soft.invalidate_inputs(InputChange::Identity, {ctx, frame}), std::invalid_argument);
}
