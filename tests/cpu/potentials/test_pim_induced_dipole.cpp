/// @file tests/cpu/potentials/test_pim_induced_dipole.cpp
/// @brief Unit tests for cpu::PimInducedDipole (SCC, Thole/TT, FD forces,
///        virial, the initial dipoles).
#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/induced_dipole.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pim_induced_dipole.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"

using namespace ATV;

namespace
{

cpu::Frame ion_pair(double r, double q0, double q1, int t0, int t1)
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
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;
    f.box = cpu::Box::cubic(50.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// Both rows of a two-atom list, for a pair much closer than its images.
const cpu::PairList kPair = [] {
    cpu::PairList list;
    list.inum = list.n_rows = list.total_pairs = 2;
    list.ilist = {0, 1};
    list.numneigh = {1, 1};
    list.firstneigh = {0, 1};
    list.neighbors = {1, 0};
    list.cutoff = 20;
    return list;
}();

/// Launch on the images and the full list that a driver would prepare.
void launch_with_images(cpu::PimInducedDipole& pim, cpu::Frame& f)
{
    ATV::test::ListedFrame fixture(f, pim.cutoff());
    pim.build({fixture.context, f});
    pim.launch({fixture.context, f, 0, 0, true, true});
}

struct PolResult
{
    double e_pol = 0;
    double mu[6]{};
    double fx[2]{}, fy[2]{}, fz[2]{};
    int iters = 0;
};

PolResult run_pim(double r, std::optional<double> thole_a, std::optional<double> tt_b, const std::vector<double>& alpha,
                  double q0 = 1.0, double q1 = -1.0)
{
    auto f = ion_pair(r, q0, q1, 1, 2);
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    cpu::PimInducedDipole pim(20.0, alpha);
    pim.set_damping(thole_a, tt_b);
    pim.set_convergence(1e-12);
    pim.set_max_iter(200);
    pim.build({ctx, f});
    pim.launch({ctx, f, 0, 0});
    PolResult out;
    out.e_pol = pim.last_pol_energy();
    out.iters = pim.last_pol_iters();
    EXPECT_TRUE(pim.last_pol_converged());
    const auto& mu = pim.last_mu();
    EXPECT_EQ(mu.size(), 6u);
    if (mu.size() >= 6u)
    {
        for (int k = 0; k < 6; ++k)
            out.mu[k] = mu[static_cast<std::size_t>(k)];
    }
    for (int i = 0; i < 2; ++i)
    {
        out.fx[i] = f.span(kAtom_fx)[i];
        out.fy[i] = f.span(kAtom_fy)[i];
        out.fz[i] = f.span(kAtom_fz)[i];
    }
    EXPECT_NEAR(f.meta.get(kEnergy), out.e_pol, 1e-14);
    // Polarization is pair energy: the total stays the sum of the terms.
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), f.meta.get(kEnergy));
    return out;
}

/// Closed-form undamped two-site SCC along x (no Thole).
/// Sites at 0 and r on x; E_i = q_j (r_i−r_j)/|r|³ ⇒
/// E0_x = −q1/r², E1_x = +q0/r²; T_xx = 2/r³.
void undamped_two_site(double r, double q0, double q1, double a0, double a1, double& e_pol, double& mu0, double& mu1)
{
    const double E0 = -q1 / (r * r); // at site 0
    const double E1 = q0 / (r * r);  // at site 1
    const double T = 2.0 / (r * r * r);
    // μ0 = a0 (E0 + T μ1); μ1 = a1 (E1 + T μ0)
    const double den = 1.0 - a0 * a1 * T * T;
    mu0 = (a0 * E0 + a0 * a1 * T * E1) / den;
    mu1 = (a1 * E1 + a1 * a0 * T * E0) / den;
    e_pol = units::UnitSystem::lj().coulomb_constant() * (-0.5 * (mu0 * E0 + mu1 * E1));
}

} // namespace

TEST(PimInducedDipole, ForceRevisionTracksDampingAndConvergenceSettings)
{
    cpu::PimInducedDipole pim(20.0, {1.0});
    const auto initial = pim.force_revision();
    pim.set_damping(0.39);
    EXPECT_EQ(pim.force_revision(), initial);
    pim.set_damping(std::nullopt);
    const auto bare = pim.force_revision();
    EXPECT_NE(bare, initial);
    pim.set_damping(std::nullopt, 1.5);
    const auto screened = pim.force_revision();
    EXPECT_NE(screened, bare);
    pim.set_convergence(1e-12);
    const auto tighter = pim.force_revision();
    EXPECT_NE(tighter, screened);
    pim.set_max_iter(500);
    EXPECT_NE(pim.force_revision(), tighter);
}

TEST(PimInducedDipole, DipoleTagsFollowOwnedRowsIncludingInactiveSites)
{
    auto f = ion_pair(3.0, 1.0, -1.0, 1, 2);
    f.span(kAtom_tag)[0] = 17;
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    cpu::PimInducedDipole pim(20.0, {0.0, 1.0});
    pim.build({ctx, f});
    pim.launch({ctx, f, 0, 0});
    ASSERT_EQ(pim.dipole_tags().size(), 2u);
    EXPECT_EQ(pim.dipole_tags()[0], 17);
    EXPECT_EQ(pim.dipole_tags()[1], 2);
    ASSERT_EQ(pim.last_mu().size(), 6u);
    EXPECT_NEAR(pim.last_mu()[0], 1.0 / 9.0, 1e-12); // alpha / r²
    EXPECT_DOUBLE_EQ(pim.last_mu()[3], 0.0);
    EXPECT_NEAR(f.span(cpu::kAtomInducedDipole[0])[0], 1.0 / 9.0, 1e-12);

    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_tag)[0] = 23;
    pim.launch({ctx, f, 0, 0});
    ASSERT_EQ(pim.dipole_tags().size(), 2u);
    EXPECT_EQ(pim.dipole_tags()[0], 23);
    EXPECT_EQ(pim.last_mu(), std::vector<double>(6, 0.0));

    for (const auto& key : cpu::kAtomInducedDipole)
    {
        EXPECT_DOUBLE_EQ(f.span(key)[0], 0.0);
        EXPECT_DOUBLE_EQ(f.span(key)[1], 0.0);
    }
    f.set_nlocal(0);
    pim.launch({ctx, f, 0, 0});
    EXPECT_TRUE(pim.dipole_tags().empty());
    EXPECT_TRUE(pim.last_mu().empty());
}

TEST(PimInducedDipole, LaunchInvalidatesPreviousSolutionOnFailure)
{
    auto f = ion_pair(3.0, 1.0, -1.0, 1, 2);
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    cpu::PimInducedDipole pim(20.0, {0.0, 1.0, 1.5});
    pim.build({ctx, f});
    pim.launch({ctx, f, 0, 0});
    ASSERT_LT(pim.last_pol_energy(), 0.0);
    pim.set_max_iter(1);
    EXPECT_THROW(pim.launch({ctx, f, 0, 0}), std::runtime_error);
    EXPECT_FALSE(pim.last_pol_converged());
    EXPECT_EQ(pim.last_pol_iters(), 1);
    EXPECT_DOUBLE_EQ(pim.last_pol_energy(), 0.0);
    EXPECT_TRUE(pim.last_mu().empty());
    EXPECT_TRUE(pim.dipole_tags().empty());
}

TEST(PimInducedDipole, LaunchMatchesUndampedTwoSiteClosedForm)
{
    const double r = 3.0;
    const double q0 = 1.0;
    const double q1 = -1.0;
    const double a0 = 1.0;
    const double a1 = 1.5;
    double e_ref = 0;
    double mu0 = 0;
    double mu1 = 0;
    undamped_two_site(r, q0, q1, a0, a1, e_ref, mu0, mu1);

    auto out = run_pim(r, std::nullopt, std::nullopt, {0.0, a0, a1});
    EXPECT_NEAR(out.e_pol, e_ref, 1e-10);
    EXPECT_NEAR(out.mu[0], mu0, 1e-10);
    EXPECT_NEAR(out.mu[1], 0.0, 1e-12);
    EXPECT_NEAR(out.mu[2], 0.0, 1e-12);
    EXPECT_NEAR(out.mu[3], mu1, 1e-10);
    EXPECT_LT(out.e_pol, 0.0);
}

TEST(PimInducedDipole, LaunchMatchesAnalyticForceForOnePolarizableSite)
{
    // Site 0 polarizable, site 1 charge-only: μ0=α E0, E0=1/r² (q=±1),
    // U=-½ k α/r⁴, F0x = 2 k α / r⁵, F1x = −F0x.
    const double r = 3.0;
    const double a0 = 1.0;
    auto out = run_pim(r, std::nullopt, std::nullopt, {0.0, a0, 0.0});
    const double k = units::UnitSystem::lj().coulomb_constant();
    const double F0 = 2.0 * k * a0 / std::pow(r, 5);
    const double U = -0.5 * k * a0 / std::pow(r, 4);
    EXPECT_NEAR(out.e_pol, U, 1e-12);
    EXPECT_NEAR(out.fx[0], F0, 1e-10);
    EXPECT_NEAR(out.fx[1], -F0, 1e-10);
}

TEST(PimInducedDipole, LaunchWithTholeDampingSoftensEnergy)
{
    auto und = run_pim(3.0, std::nullopt, std::nullopt, {0.0, 1.0, 1.5});
    auto th = run_pim(3.0, 0.39, std::nullopt, {0.0, 1.0, 1.5});
    EXPECT_NE(und.e_pol, th.e_pol);
    EXPECT_TRUE(std::isfinite(th.e_pol));
    EXPECT_LT(th.e_pol, 0.0);
    // Thole softens short-range induction → |E_pol| typically smaller
    EXPECT_LT(std::fabs(th.e_pol), std::fabs(und.e_pol));
}

TEST(PimInducedDipole, LaunchWithTangToenniesDampingStaysFinite)
{
    auto out = run_pim(3.0, std::nullopt, /*tt_b=*/1.5, {0.0, 1.0, 1.5});
    EXPECT_TRUE(std::isfinite(out.e_pol));
    EXPECT_LT(out.e_pol, 0.0);
    EXPECT_GT(out.iters, 0);
}

TEST(PimInducedDipole, LaunchWithZeroPolarizabilityGivesZeroEnergyAndForce)
{
    auto out = run_pim(3.0, 0.39, std::nullopt, {0.0, 0.0, 0.0});
    EXPECT_NEAR(out.e_pol, 0.0, 1e-15);
    EXPECT_NEAR(out.fx[0], 0.0, 1e-15);
    EXPECT_NEAR(out.fx[1], 0.0, 1e-15);
}

TEST(PimInducedDipole, LaunchForceMatchesFiniteDifference)
{
    // Central FD of E_pol; undamped mutual induction isolates the μ–μ force,
    // Thole damping adds the screened tensor.
    const double r0 = 3.0;
    const double h = 1e-5;
    const std::vector<double> alpha = {0.0, 1.0, 1.5};
    for (const std::optional<double> thole : {std::optional<double>{}, std::optional<double>{0.39}})
    {
        SCOPED_TRACE(thole.value_or(0));
        auto at = [&](double r) { return run_pim(r, thole, std::nullopt, alpha).e_pol; };
        const double dEdr = (at(r0 + h) - at(r0 - h)) / (2.0 * h);
        auto out = run_pim(r0, thole, std::nullopt, alpha);
        EXPECT_NEAR(out.fx[0], dEdr, 5e-6);
        EXPECT_NEAR(out.fx[1], -dEdr, 5e-6);
        if (thole)
        {
            EXPECT_NEAR(out.fy[0], 0.0, 1e-10);
            EXPECT_NEAR(out.fz[0], 0.0, 1e-10);
        }
        EXPECT_NEAR(out.fx[0] + out.fx[1], 0.0, 1e-10);
    }
}

TEST(PimInducedDipole, AsNeighborConsumerRequestsFullList)
{
    const cpu::PimInducedDipole pim(20.0, {0.0, 1.0});
    ASSERT_NE(pim.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(pim.as_neighbor_consumer()->neighbor_cutoff(), pim.cutoff());
    EXPECT_EQ(pim.as_neighbor_consumer()->neighbor_list_mode(), cpu::NeighborListMode::Full);
}

TEST(PimInducedDipole, LaunchRejectsMissingList)
{
    auto f = ion_pair(3.0, 1.0, -1.0, 1, 2);
    cpu::Context ctx;
    cpu::PimInducedDipole pim(20.0, {0.0, 1.0, 1.5});
    pim.build({ctx, f});
    EXPECT_THROW(pim.launch({ctx, f, 0, 0}), std::runtime_error);
}

/// Dipoles, energy, forces and virial of an ionic crystal against the direct
/// sum over the nearest images, in cells wider and narrower than twice the cutoff.
TEST(PimInducedDipole, LaunchMatchesDirectSumOverNearestImages)
{
    constexpr int n = 27;
    for (const double cutoff : {3.9, 6.0})
    {
        SCOPED_TRACE(cutoff);
        cpu::Frame f(n);
        Mat3 cell = Mat3::diagonal(9., 9., 9.);
        cell(0, 1) = 1.5;
        f.box = cpu::Box(cell);
        std::vector<Vec3> x(n);
        const double alpha[] = {0.4, 0.7};
        std::vector<double> q(n);
        for (int i = 0; i < n; ++i)
        {
            const int layer = i / 9;
            const double e = 0.03 * std::sin(12.9 * i);
            x[i] = f.box.to_cartesian({(i % 3) / 3. + e, (i / 3 % 3) / 3. - e, layer / 3. + e});
            q[i] = i % 2 ? -1 : 1;
            f.span(kAtom_x)[i] = x[i][0];
            f.span(kAtom_y)[i] = x[i][1];
            f.span(kAtom_z)[i] = x[i][2];
            f.span(kAtom_charge)[i] = q[i];
            f.span(kAtom_type)[i] = 1 + i % 2;
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        for (int c = 0; c < 6; ++c)
            f.meta.get(kStress)[c] = 0;
        cpu::PimInducedDipole pim(cutoff, {0, alpha[0], alpha[1]});
        pim.set_damping(std::nullopt);
        pim.set_convergence(1e-13);
        launch_with_images(pim, f);

        const auto& mu = pim.last_mu();
        const double k = units::UnitSystem::lj().coulomb_constant();
        double energy = 0;
        double stress[6]{};
        const auto dipole = [&](std::size_t i) { return Vec3{mu[3 * i], mu[3 * i + 1], mu[3 * i + 2]}; };
        for (int i = 0; i < n; ++i)
        {
            const Vec3 mi = dipole(i);
            Vec3 permanent;
            Vec3 induced;
            Vec3 force;
            for (int j = 0; j < n; ++j)
            {
                Vec3 d = x[i] - x[j];
                f.box.min_image(d[0], d[1], d[2]);
                const double r = d.norm();
                if (i == j || r >= cutoff)
                    continue;
                const Vec3 mj = dipole(j);
                const double r3 = r * r * r;
                const double r5 = r3 * r * r;
                const double u = mi.dot(d);
                const double v = mj.dot(d);
                permanent = permanent + d * (q[j] / r3);
                induced = induced + d * (3 * v / r5) - mj * (1 / r3);
                // Minus the gradient of the charge-dipole and dipole-dipole energies.
                const Vec3 pair = (mi * q[j] - mj * q[i]) * (1 / r3) + d * (3 * (q[i] * v - q[j] * u) / r5) +
                                  (d * mi.dot(mj) + mi * v + mj * u) * (3 / r5) - d * (15 * u * v / (r5 * r * r));
                force = force + pair;
                const double w[] = {d[0] * pair[0], d[1] * pair[1], d[2] * pair[2],
                                    d[0] * pair[1], d[0] * pair[2], d[1] * pair[2]};
                for (int c = 0; c < 6; ++c)
                    stress[c] += 0.5 * k * w[c];
            }
            energy -= 0.5 * k * mi.dot(permanent);
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(mi[c], alpha[i % 2] * (permanent[c] + induced[c]), 1e-12);
            EXPECT_NEAR(f.span(kAtom_fx)[i], k * force[0], 1e-11);
            EXPECT_NEAR(f.span(kAtom_fy)[i], k * force[1], 1e-11);
            EXPECT_NEAR(f.span(kAtom_fz)[i], k * force[2], 1e-11);
        }
        EXPECT_NEAR(pim.last_pol_energy(), energy, 1e-11);
        for (int c = 0; c < 6; ++c)
            EXPECT_NEAR(f.meta.get(kStress)[c], stress[c], 1e-10);
    }
}

TEST(PimInducedDipole, ConstructorRejectsBadCutoffOrPolarizability)
{
    EXPECT_THROW(cpu::PimInducedDipole(-1.0, {1.0}), std::invalid_argument);
    EXPECT_THROW(cpu::PimInducedDipole(1.0, {-0.1}), std::invalid_argument);
}

TEST(PimInducedDipole, LaunchThrowsWhenSelfConsistencyUnconverged)
{
    auto f = ion_pair(0.8, 1.0, -1.0, 1, 2);
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    // Huge α + tight tol + max_iter=1 → throw
    cpu::PimInducedDipole pim(20.0, {0.0, 80.0, 80.0});
    pim.set_damping(std::nullopt);
    pim.set_convergence(1e-16);
    pim.set_max_iter(1);
    pim.build({ctx, f});
    EXPECT_THROW(pim.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(PimInducedDipole, LaunchVirialMatchesDimerPairForm)
{
    // Two atoms: W = r_01 ⊗ F_01, so W_xx = (x0−x1)·F0x for the axis-aligned
    // dimer; every other Voigt component vanishes (transverse forces are 0).
    const double r = 3.0;
    auto f = ion_pair(r, 1.0, -1.0, 1, 2);
    for (int c = 0; c < 6; ++c)
        f.meta.get(kStress)[c] = 0;
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    cpu::PimInducedDipole pim(20.0, {0.0, 1.0, 1.5});
    pim.set_convergence(1e-12);
    pim.set_max_iter(200);
    pim.build({ctx, f});
    pim.launch({ctx, f, 0, 0});

    const double f0x = f.span(kAtom_fx)[0];
    const double w_xx_want = (0.0 - r) * f0x; // r_01 = x0 − x1 = −r
    EXPECT_NEAR(f.meta.get(kStress)[0], w_xx_want, 1e-12);
    EXPECT_LT(f.meta.get(kStress)[0], 0.0); // attraction ⇒ tensile
    for (int c = 1; c < 6; ++c)
        EXPECT_NEAR(f.meta.get(kStress)[c], 0.0, 1e-12) << "Voigt c=" << c;
}

TEST(PimInducedDipole, LaunchVirialTraceMatchesFiniteDifferenceScaling)
{
    // Undamped forces are exact gradients, so trace(W) = −dE/ds under
    // uniform scaling of coordinates AND box (s = 1 ± h). Non-symmetric
    // 4-ion periodic configuration; min-image active (L/2 < spread paths).
    const double L0 = 8.0;
    const double x0[4] = {0.0, 2.5, 0.4, 6.9};
    const double y0[4] = {0.0, 0.6, 2.8, 6.2};
    const double z0[4] = {0.0, 0.3, 1.1, 7.0};
    const double q[4] = {1.0, -1.0, 1.0, -1.0};
    const std::vector<double> alpha = {0.0, 1.0, 1.5};
    const int t[4] = {1, 2, 1, 2};

    auto energy_and_stress = [&](double s, double* w6) {
        cpu::Frame f(4);
        for (int i = 0; i < 4; ++i)
        {
            f.span(kAtom_x)[i] = s * x0[i];
            f.span(kAtom_y)[i] = s * y0[i];
            f.span(kAtom_z)[i] = s * z0[i];
            f.span(kAtom_charge)[i] = q[i];
            f.span(kAtom_type)[i] = t[i];
            f.span(kAtom_mass)[i] = 1.0;
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.box = cpu::Box::cubic(s * L0);
        f.meta.get(kEnergy) = 0;
        for (int c = 0; c < 6; ++c)
            f.meta.get(kStress)[c] = 0;
        cpu::PimInducedDipole pim(3.9, alpha);
        pim.set_damping(std::nullopt);
        pim.set_convergence(1e-13);
        pim.set_max_iter(500);
        launch_with_images(pim, f);
        if (w6)
        {
            for (int c = 0; c < 6; ++c)
                w6[c] = f.meta.get(kStress)[c];
        }
        return f.meta.get(kEnergy);
    };

    double w[6];
    energy_and_stress(1.0, w);
    const double trace = w[0] + w[1] + w[2];
    const double h = 1e-5;
    const double dEds = (energy_and_stress(1.0 + h, nullptr) - energy_and_stress(1.0 - h, nullptr)) / (2.0 * h);
    ASSERT_NE(trace, 0.0);
    EXPECT_NEAR(trace, -dEds, std::max(1e-8, 1e-5 * std::fabs(trace)));
}

TEST(PimInducedDipole, LaunchLeavesVirialUntouchedWhenUnpolarizable)
{
    auto f = ion_pair(3.0, 1.0, -1.0, 1, 2);
    for (int c = 0; c < 6; ++c)
        f.meta.get(kStress)[c] = 0;
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    cpu::PimInducedDipole pim(20.0, {0.0, 0.0, 0.0});
    pim.set_convergence(1e-12);
    pim.set_max_iter(200);
    pim.build({ctx, f});
    pim.launch({ctx, f, 0, 0});
    for (int c = 0; c < 6; ++c)
        EXPECT_EQ(f.meta.get(kStress)[c], 0.0) << "Voigt c=" << c;
}

TEST(PimInducedDipole, LaunchUsesInitialDipolesOnce)
{
    auto fa = ion_pair(3.0, 1.0, -1.0, 1, 2);
    auto fb = ion_pair(3.0, 1.0, -1.0, 1, 2);
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    const std::vector<double> alpha{0.0, 1.0, 1.5};

    cpu::PimInducedDipole cold(20.0, alpha);
    cold.set_convergence(1e-12);
    cold.set_max_iter(200);
    cold.build({ctx, fa});
    cold.launch({ctx, fa, 0, 0});

    cpu::PimInducedDipole warm(20.0, alpha);
    warm.set_convergence(1e-12);
    warm.set_max_iter(200);
    warm.build({ctx, fb});
    warm.set_initial_dipoles(cold.last_mu()); // exact solution as guess
    warm.launch({ctx, fb, 0, 0});

    EXPECT_LE(warm.last_pol_iters(), 2);
    EXPECT_NEAR(warm.last_pol_energy(), cold.last_pol_energy(), 1e-12);
    ASSERT_EQ(warm.last_mu().size(), cold.last_mu().size());
    for (std::size_t k = 0; k < cold.last_mu().size(); ++k)
        EXPECT_NEAR(warm.last_mu()[k], cold.last_mu()[k], 1e-12);

    // The next launch starts from zero again.
    warm.launch({ctx, fb, 0, 1});
    EXPECT_EQ(warm.last_pol_iters(), cold.last_pol_iters());
}

TEST(PimInducedDipole, LaunchIgnoresInitialDipolesOfWrongSize)
{
    auto fa = ion_pair(3.0, 1.0, -1.0, 1, 2);
    auto fb = ion_pair(3.0, 1.0, -1.0, 1, 2);
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    const std::vector<double> alpha{0.0, 1.0, 1.5};

    cpu::PimInducedDipole a(20.0, alpha);
    a.set_convergence(1e-12);
    a.set_max_iter(200);
    a.build({ctx, fa});
    a.launch({ctx, fa, 0, 0});

    cpu::PimInducedDipole b(20.0, alpha);
    b.set_convergence(1e-12);
    b.set_max_iter(200);
    b.build({ctx, fb});
    b.set_initial_dipoles({1.0, 2.0}); // wrong size → cold start
    b.launch({ctx, fb, 0, 0});

    EXPECT_EQ(b.last_pol_iters(), a.last_pol_iters());
    EXPECT_DOUBLE_EQ(b.last_pol_energy(), a.last_pol_energy());
}

TEST(PimInducedDipole, SettersRejectInvalidValues)
{
    cpu::PimInducedDipole pim(20, {0, 1, 0});
    for (const double bad : {-1.0, 0.0, static_cast<double>(NAN), static_cast<double>(INFINITY)})
    {
        EXPECT_THROW(pim.set_damping(bad), std::invalid_argument);
        EXPECT_THROW(pim.set_damping(0.39, bad), std::invalid_argument);
        EXPECT_THROW(pim.set_convergence(bad), std::invalid_argument);
    }
    EXPECT_THROW(pim.set_max_iter(0), std::invalid_argument);
    EXPECT_EQ(pim.thole_a(), 0.39);
    EXPECT_FALSE(pim.tt_b().has_value());
    EXPECT_DOUBLE_EQ(pim.tol(), 1e-10);
    EXPECT_EQ(pim.max_iter(), 100);
}

TEST(PimInducedDipole, LaunchDifferentiatesScreenedTensorOffAxis)
{
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    for (double second : {0.0, 1.5})
    {
        cpu::PimInducedDipole pim(20, {0, 1, second});
        pim.set_convergence(1e-13);
        pim.set_damping(0.39, 1.5);
        auto f = ion_pair(1, 1, -1, 1, 2);
        f.span(kAtom_y)[1] = -2;
        f.span(kAtom_z)[1] = 2;
        pim.build({ctx, f});
        pim.launch({ctx, f, 0, 0});
        const double fx = f.span(kAtom_fx)[0];
        EXPECT_NEAR(f.meta.get(kStress)[3], 2 * fx, 1e-13);
        EXPECT_NEAR(f.meta.get(kStress)[4], -2 * fx, 1e-13);
        EXPECT_NEAR(f.meta.get(kStress)[5], 4 * fx, 1e-13);
        constexpr double h = 1e-5;
        f.span(kAtom_x)[1] = 1 + h;
        pim.launch({ctx, f, 0, 1});
        const double plus = pim.last_pol_energy();
        f.span(kAtom_x)[1] = 1 - h;
        pim.launch({ctx, f, 0, 2});
        EXPECT_NEAR(fx, (plus - pim.last_pol_energy()) / (2 * h), 1e-10);
    }
}

TEST(PimInducedDipole, LaunchRequiresStrictUpdateThreshold)
{
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    auto f = ion_pair(2, 1, -1, 1, 2);
    cpu::PimInducedDipole pim(20, {0, 1, 0});
    pim.set_damping(std::nullopt);
    pim.set_convergence(0.25);
    pim.set_max_iter(2);
    pim.build({ctx, f});
    pim.launch({ctx, f, 0, 0});
    EXPECT_EQ(pim.last_pol_iters(), 2);
    pim.set_convergence(0.26);
    pim.launch({ctx, f, 0, 1});
    EXPECT_EQ(pim.last_pol_iters(), 1);
}

TEST(PimInducedDipole, LaunchRejectsNonfiniteUpdate)
{
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    auto f = ion_pair(2, 1, NAN, 1, 2);
    cpu::PimInducedDipole pim(20, {0, 1, 0});
    pim.build({ctx, f});
    EXPECT_THROW(pim.launch({ctx, f, 0, 0}), std::runtime_error);
    EXPECT_FALSE(pim.last_pol_converged());
}

TEST(PimInducedDipole, LaunchRejectsGrowthBeyondBuiltWorkspace)
{
    cpu::Context ctx;
    ctx.md.full_pair_list = &kPair;
    auto f = ion_pair(3, 1, -1, 1, 2);
    cpu::PimInducedDipole pim(20, {0, 1, 1.5});
    pim.build({ctx, f});
    cpu::Frame larger(128);
    EXPECT_THROW(pim.launch({ctx, larger, 0, 0}), std::runtime_error);
}
