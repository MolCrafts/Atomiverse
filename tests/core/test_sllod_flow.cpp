/// @file tests/core/test_sllod_flow.cpp
/// @brief Unit tests of core/sllod_flow.h: the `SllodFlow` state and the
///        free functions of LAMMPS ERATE / SLLOD / PBC / NHC / box-flip
///        (`sllod_erate_rates`, `sllod_box_at`, `sllod_refresh`,
///        `sllod_drift`, `sllod_pbc`, `sllod_nhc_half`, `sllod_advance_box`, ...).
///
/// These numbers are transcribed from `fix_deform`, `fix_nvt_sllod`,
/// `compute_temp_deform`, `fix_nh`, `domain` and `neighbor` (LAMMPS
/// e8c4c278a8). They do not call the integrator, so a login-node compile
/// of the headers can run them.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/core/units.h"

#include "cpu/dynamics/lammps_nhc_reference.h"

using ATV::md::kFlowX;
using ATV::md::kFlowXY;
using ATV::md::kFlowYZ;
using ATV::md::sllod_advance_box;
using ATV::md::sllod_apply_bias;
using ATV::md::sllod_apply_flip;
using ATV::md::sllod_box_at;
using ATV::md::sllod_chain_masses;
using ATV::md::sllod_deform_bias;
using ATV::md::sllod_drift;
using ATV::md::sllod_edge_shift;
using ATV::md::sllod_erate_rates;
using ATV::md::sllod_flip_pending;
using ATV::md::sllod_image_flip;
using ATV::md::sllod_invert;
using ATV::md::sllod_multiply_shape_shape;
using ATV::md::sllod_nhc_half;
using ATV::md::sllod_pbc;
using ATV::md::sllod_refresh;
using ATV::md::SllodFlow;

namespace
{

/// Refreshed flow of a 10 x 8 x 6 box under uniaxial x strain at rate 0.01.
SllodFlow uniaxial_flow()
{
    const double h0[6] = {10, 8, 6, 0, 0, 0};
    SllodFlow flow{};
    for (int i = 0; i < 6; ++i)
        flow.h[i] = h0[i];
    sllod_erate_rates(h0, 0.01, kFlowX, flow.h_rate, flow.h_ratelo);
    EXPECT_TRUE(sllod_refresh(flow));
    return flow;
}

/// Refreshed flow of a 10 x 8 x 6 box under xy shear at rate 0.02.
SllodFlow shear_xy_flow()
{
    const double h0[6] = {10, 8, 6, 0, 0, 0};
    SllodFlow flow{};
    for (int i = 0; i < 6; ++i)
        flow.h[i] = h0[i];
    double h_ratelo[6]{};
    sllod_erate_rates(h0, 0.02, kFlowXY, flow.h_rate, h_ratelo);
    EXPECT_TRUE(sllod_refresh(flow));
    return flow;
}

SllodFlow make_flow(const double* h0, double rate, double dt, int dir)
{
    SllodFlow flow{};
    for (int i = 0; i < 6; ++i)
        flow.h0[i] = flow.h[i] = h0[i];
    flow.rate = rate;
    flow.dt = dt;
    flow.dir = dir;
    sllod_erate_rates(h0, rate, dir, flow.h_rate, flow.h_ratelo);
    EXPECT_TRUE(sllod_refresh(flow));
    return flow;
}

} // namespace

TEST(SllodFlow, SllodMultiplyShapeShapeMatchesVoigtProduct)
{
    const double one[6] = {0.1, 0.2, 0.3, 0.01, 0.02, 0.04};
    const double two[6] = {0.5, 0.25, 0.2, -0.1, 0.05, -0.2};
    double ans[6]{};
    sllod_multiply_shape_shape(one, two, ans);
    const double want[6] = {0.05, 0.05, 0.06, -0.018, 0.005, -0.01};
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(ans[i], want[i], 1e-15) << i;
}

TEST(SllodFlow, SllodErateRatesSetsUniaxialAndShearRates)
{
    const double h0[6] = {10, 8, 6, 0, 0, 0};
    double h_rate[6]{};
    double h_ratelo[6]{};
    sllod_erate_rates(h0, 0.01, kFlowX, h_rate, h_ratelo);
    EXPECT_NEAR(h_rate[0], 0.1, 0);
    EXPECT_NEAR(h_ratelo[0], -0.05, 0);
    for (int i = 1; i < 6; ++i)
    {
        EXPECT_EQ(h_rate[i], 0.0);
        EXPECT_EQ(h_ratelo[i], 0.0);
    }

    double s_rate[6]{};
    double s_ratelo[6]{};
    sllod_erate_rates(h0, 0.02, kFlowXY, s_rate, s_ratelo);
    EXPECT_NEAR(s_rate[5], 0.16, 1e-15);
    for (double i : s_ratelo)
        EXPECT_EQ(i, 0.0);
}

TEST(SllodFlow, SllodBoxAtAdvancesUniaxialEdgeAndShearTilt)
{
    const double h0[6] = {10, 8, 6, 0, 0, 0};
    double h[6]{};
    sllod_box_at(h0, 0.01, 0.1, kFlowX, 1, h);
    EXPECT_NEAR(h[0], 10.01, 1e-12);
    double t[6]{};
    sllod_box_at(h0, 0.02, 0.1, kFlowXY, 1, t);
    EXPECT_NEAR(t[5], 0.016, 1e-15);
}

TEST(SllodFlow, SllodEdgeShiftCentresUniaxialGrowthAndIgnoresTilt)
{
    const double h0[6] = {10, 8, 6, 0, 0, 0};
    double h[6]{};
    sllod_box_at(h0, 0.01, 0.1, kFlowX, 1, h);
    EXPECT_NEAR(sllod_edge_shift(h0[0], h[0], kFlowX), 0.005, 1e-15);
    double t[6]{};
    sllod_box_at(h0, 0.02, 0.1, kFlowXY, 1, t);
    EXPECT_EQ(sllod_edge_shift(h0[5], t[5], kFlowXY), 0.0);
}

TEST(SllodFlow, SllodRefreshSetsUniaxialAndShearVelocityGradient)
{
    const SllodFlow uni = uniaxial_flow();
    EXPECT_NEAR(uni.grad_u[0], 0.01, 1e-15);
    const SllodFlow shear = shear_xy_flow();
    EXPECT_NEAR(shear.grad_u[5], 0.02, 1e-15);
}

TEST(SllodFlow, SllodApplyBiasAddsStreamingVelocity)
{
    const SllodFlow uni = uniaxial_flow();
    double vx = 0;
    double vy = 0;
    double vz = 0;
    sllod_apply_bias(vx, vy, vz, 10, 0, 0, uni);
    EXPECT_NEAR(vx, 0.05, 1e-15);

    const SllodFlow shear = shear_xy_flow();
    vx = vy = vz = 0;
    sllod_apply_bias(vx, vy, vz, 0, 0, 0, shear);
    EXPECT_NEAR(vx, 0.0, 1e-15);
    vx = vy = vz = 0;
    sllod_apply_bias(vx, vy, vz, 0, 8, 0, shear);
    EXPECT_NEAR(vx, 0.16, 1e-15);
}

TEST(SllodFlow, SllodDeformBiasMatchesStreamingVelocity)
{
    const SllodFlow uni = uniaxial_flow();
    double bx = 0;
    double by = 0;
    double bz = 0;
    sllod_deform_bias(10, 0, 0, uni.h_inv, uni.h_rate, uni.h_ratelo, bx, by, bz);
    EXPECT_NEAR(bx, 0.05, 1e-15);
    EXPECT_NEAR(by, 0.0, 1e-15);
    EXPECT_NEAR(bz, 0.0, 1e-15);

    const SllodFlow shear = shear_xy_flow();
    sllod_deform_bias(0, 8, 0, shear.h_inv, shear.h_rate, shear.h_ratelo, bx, by, bz);
    EXPECT_NEAR(bx, 0.16, 1e-15);
}

TEST(SllodFlow, SllodInvertInvertsTiltedCellAndRejectsSingularOne)
{
    const double h[6] = {10, 8, 6, 0.3, -0.2, 1.5};
    double h_inv[6]{};
    ASSERT_TRUE(sllod_invert(h, h_inv));
    EXPECT_NEAR(h_inv[0], 0.1, 1e-15);
    EXPECT_NEAR(h_inv[1], 0.125, 1e-15);
    EXPECT_NEAR(h_inv[2], 1.0 / 6.0, 1e-15);
    EXPECT_NEAR(h_inv[3], -0.3 / 48.0, 1e-15);
    EXPECT_NEAR(h_inv[4], 2.05 / 480.0, 1e-15);
    EXPECT_NEAR(h_inv[5], -1.5 / 80.0, 1e-15);
    const double bad[6] = {0, 8, 6, 0, 0, 0};
    EXPECT_FALSE(sllod_invert(bad, h_inv));
}

TEST(SllodFlow, SllodDriftKeepsCentreAtomFixed)
{
    const double h[6] = {10, 10, 10, 0, 0, 0};
    const auto flow = make_flow(h, .01, .1, kFlowX);
    double x = 5;
    double y = 1;
    double z = 2;
    double vx = 0;
    double vy = 0;
    double vz = 0;
    sllod_apply_bias(vx, vy, vz, x, y, z, flow);
    sllod_drift(flow, x, y, z, vx, vy, vz);
    EXPECT_NEAR(x, 5.0, 1e-12);
    EXPECT_NEAR(y, 1.0, 1e-12);
    EXPECT_NEAR(z, 2.0, 1e-12);
    EXPECT_NEAR(vx, 0.0, 1e-15);
}

TEST(SllodFlow, SllodDriftMatchesUniaxialStep)
{
    const double h[6] = {10, 10, 10, 0, 0, 0};
    const auto flow = make_flow(h, .01, .1, kFlowX);
    double x = 7;
    double y = 1;
    double z = 2;
    double vx = 0.2;
    double vy = 0.1;
    double vz = -0.05;
    sllod_apply_bias(vx, vy, vz, x, y, z, flow);
    sllod_drift(flow, x, y, z, vx, vy, vz);
    // Laboratory vx = 0.2 + 0.01 * (7 - 5), constant during the drift.
    EXPECT_NEAR(x, 7.022, 1e-12);
    EXPECT_NEAR(y, 1.01, 1e-12);
    EXPECT_NEAR(z, 1.995, 1e-12);
    EXPECT_NEAR(vx, 0.22, 1e-12);
    EXPECT_NEAR(vy, 0.1, 1e-12);
    EXPECT_NEAR(vz, -0.05, 1e-12);
}

TEST(SllodFlow, SllodPbcWrapsPositionAndRemapsVelocity)
{
    const double h[6] = {10, 10, 10, 0, 0, 0};
    double h_inv[6]{};
    ASSERT_TRUE(sllod_invert(h, h_inv));
    const double h_rate[6] = {0.1, 0, 0, 0, 0, 0};
    double x = -0.1;
    double y = 1;
    double z = 2;
    double vx = 0.3;
    double vy = 0;
    double vz = 0;
    sllod_pbc(x, y, z, vx, vy, vz, h, h_inv, h_rate);
    EXPECT_NEAR(x, 9.9, 1e-12);
    EXPECT_NEAR(vx, 0.4, 1e-12);

    x = -10.1;
    vx = 0;
    sllod_pbc(x, y, z, vx, vy, vz, h, h_inv, h_rate);
    EXPECT_NEAR(x, 9.9, 1e-12);
    EXPECT_NEAR(vx, 0.2, 1e-12);

    const double tilted[6] = {10, 10, 10, 0, 0, 2};
    double inv[6]{};
    ASSERT_TRUE(sllod_invert(tilted, inv));
    const double rate[6] = {0.1, 0, 0, 0, 0, 0.16};
    x = -0.1;
    y = 0;
    z = 0;
    vx = 0;
    vy = 0;
    vz = 0;
    sllod_pbc(x, y, z, vx, vy, vz, tilted, inv, rate);
    EXPECT_NEAR(x, 9.9, 1e-12);
    EXPECT_NEAR(vx, 0.1, 1e-12);
}

TEST(SllodFlow, SllodPbcReportsLatticeTranslationForImageFlags)
{
    // Tilted xy and yz cell; the wrapped row plus H·shift is the input row.
    const double h[6] = {10, 9, 8, 1.5, -1.0, 2.5};
    double h_inv[6]{};
    ASSERT_TRUE(sllod_invert(h, h_inv));
    const double h_rate[6] = {0, 0, 0, 0, 0, 0};
    const double x0 = 23.0;
    const double y0 = -2.0;
    const double z0 = 17.5;
    double x = x0;
    double y = y0;
    double z = z0;
    double vx = 0;
    double vy = 0;
    double vz = 0;
    int shift[3] = {9, 9, 9};
    sllod_pbc(x, y, z, vx, vy, vz, h, h_inv, h_rate, shift);
    EXPECT_EQ(shift[2], 2);
    // Voigt h: lx ly lz yz xz xy; lattice a = (lx,0,0), b = (xy,ly,0),
    // c = (xz,yz,lz).
    EXPECT_NEAR(x + h[0] * shift[0] + h[5] * shift[1] + h[4] * shift[2], x0, 1e-12);
    EXPECT_NEAR(y + h[1] * shift[1] + h[3] * shift[2], y0, 1e-12);
    EXPECT_NEAR(z + h[2] * shift[2], z0, 1e-12);
    // In the cell: fractional coordinates in [0, 1).
    const double lam2 = h_inv[2] * z;
    const double lam1 = h_inv[1] * y + h_inv[3] * z;
    const double lam0 = h_inv[0] * x + h_inv[5] * y + h_inv[4] * z;
    for (double lam : {lam0, lam1, lam2})
    {
        EXPECT_GE(lam, 0.0);
        EXPECT_LT(lam, 1.0);
    }
}

TEST(SllodFlow, SllodApplyBiasRestoresVelocityRemovedByDeformBias)
{
    SllodFlow flow{};
    flow.h[0] = 12;
    flow.h[1] = 8;
    flow.h[2] = 6;
    const double h0[6] = {10, 8, 6, 0, 0, 0};
    sllod_erate_rates(h0, 0.01, kFlowX, flow.h_rate, flow.h_ratelo);
    ASSERT_TRUE(sllod_refresh(flow));
    const double x = 3.5;
    const double y = 1.25;
    const double z = 2.5;
    double vx = 0.4;
    double vy = -0.2;
    double vz = 0.1;
    const double vx0 = vx;
    const double vy0 = vy;
    const double vz0 = vz;
    double bx = 0;
    double by = 0;
    double bz = 0;
    sllod_deform_bias(x, y, z, flow.h_inv, flow.h_rate, flow.h_ratelo, bx, by, bz);
    vx -= bx;
    vy -= by;
    vz -= bz;
    sllod_apply_bias(vx, vy, vz, x, y, z, flow);
    EXPECT_NEAR(vx, vx0, 1e-12);
    EXPECT_NEAR(vy, vy0, 1e-12);
    EXPECT_NEAR(vz, vz0, 1e-12);
}

TEST(SllodFlow, SllodChainMassesMatchesLammpsEtaMass)
{
    // Single link: Q = N_f k_B T tau^2.
    const double kB = ATV::units::UnitSystem::lj().boltzmann_constant();
    const double T = 0.025851999786;
    const double tau1 = 100;
    const double ndof1 = 3;
    double mass1 = 0;
    sllod_chain_masses(&mass1, 1, ndof1, kB * T, tau1);
    EXPECT_NEAR(mass1, ndof1 * kB * T * tau1 * tau1, 1e-15);

    const double kT = kB * 300.0;
    const double ndof = 45;
    const double tau = 20;
    const double dt = 2;
    for (int m : {1, 2, 3, 5})
    {
        atv_test::LammpsNhc ref(m, ndof, kT, tau, dt);
        std::vector<double> mass(m, 0.0);
        sllod_chain_masses(mass.data(), m, ndof, kT, tau);
        for (int k = 0; k < m; ++k)
            EXPECT_DOUBLE_EQ(mass[k], ref.eta_mass[k]) << "m=" << m;
    }
}

TEST(SllodFlow, SllodNhcHalfSingleLinkMatchesClosedForm)
{
    const double kB = ATV::units::UnitSystem::lj().boltzmann_constant();
    const double ndof = 3;
    // lj units (boltz = 1): T is the metal k_B·300 K in eV, so the pins
    // below keep their pre-lj magnitudes.
    const double T = 0.025851999786;
    const double tau = 100;
    const double dt = 1;
    const double ke_target = ndof * kB * T;
    EXPECT_NEAR(ke_target, 0.077555999358, 1e-12);

    double eta = 0;
    double eta_dot = 0;
    double mass = 0;
    sllod_chain_masses(&mass, 1, ndof, kB * T, tau);
    double ke = ke_target;
    const double scale = sllod_nhc_half(&eta, &eta_dot, &mass, 1, ke, ke_target, kB * T, dt);
    EXPECT_NEAR(scale, std::exp(-1.25e-5), 1e-15);
    EXPECT_NEAR(-2.0 * std::log(scale), 2.5e-5, 1e-15);
    // LAMMPS carries t_current *= factor_eta^2 into the next half-step.
    EXPECT_NEAR(ke, ke_target * scale * scale, 1e-16);

    double eq_eta = 0;
    double eq_dot = 0;
    double eq_ke = 0.5 * ke_target;
    const double eq_scale = sllod_nhc_half(&eq_eta, &eq_dot, &mass, 1, eq_ke, ke_target, kB * T, dt);
    EXPECT_NEAR(eq_scale, 1.0, 1e-15);
    EXPECT_NEAR(eq_dot, 0.0, 1e-18);
}

TEST(SllodFlow, SllodNhcHalfMatchesLammpsNhcTempIntegrate)
{
    // Chains of several lengths over half-steps whose measured KE jumps
    // between calls (as final_integrate's fresh measurement does).
    const double kT = ATV::units::UnitSystem::lj().boltzmann_constant() * 300.0;
    const double ndof = 45;
    const double tau = 20;
    const double dt = 2;
    for (int m : {1, 2, 3, 5})
    {
        atv_test::LammpsNhc ref(m, ndof, kT, tau, dt);
        std::vector<double> eta(m, 0.0);
        std::vector<double> dot(m, 0.0);
        std::vector<double> mass(m, 0.0);
        sllod_chain_masses(mass.data(), m, ndof, kT, tau);
        double ke_ref = 1.7 * 0.5 * ndof * kT;
        double ke = ke_ref;
        for (int call = 0; call < 40; ++call)
        {
            if (call % 2 == 1)
            {
                ke_ref *= 1.0 + 0.01 * std::sin(0.7 * call);
                ke = ke_ref;
            }
            const double want = ref.integrate(ke_ref);
            const double got = sllod_nhc_half(eta.data(), dot.data(), mass.data(), m, ke, ndof * kT, kT, dt);
            ASSERT_NEAR(got, want, 1e-14) << "m=" << m << " call " << call;
            ASSERT_NEAR(ke, ke_ref, 1e-14 * ke_ref);
            for (int k = 0; k < m; ++k)
            {
                ASSERT_NEAR(eta[k], ref.eta[k], 1e-13 * (1 + std::abs(eta[k])))
                    << "m=" << m << " link " << k << " call " << call;
                ASSERT_NEAR(dot[k], ref.eta_dot[k], 1e-13 * (1e-3 + std::abs(dot[k])))
                    << "m=" << m << " link " << k << " call " << call;
            }
        }
        if (m > 1)
        {
            EXPECT_NE(dot[1], 0.0) << "outer links must move";
        }
    }
}

TEST(SllodFlow, SllodAdvanceBoxFlipsXyTiltPastHalfAndContinuesLinearPath)
{
    // xy grows by rate * ly * dt = 0.09 per step from 4.8 (lx = 10).
    const double h0[6] = {10, 9, 8, 0, 0, 4.8};
    SllodFlow flow = make_flow(h0, 0.01, 1.0, kFlowXY);
    int flipped_at = -1;
    for (long long step = 1; step <= 6; ++step)
    {
        sllod_advance_box(flow, step);
        ASSERT_TRUE(sllod_refresh(flow));
        EXPECT_NEAR(flow.h[kFlowXY], 4.8 + 0.09 * step, 1e-12);
        if (sllod_flip_pending(flow))
        {
            flipped_at = static_cast<int>(step);
            break;
        }
    }
    // 4.8 + 3 * 0.09 = 5.07 > 5: decided at the third end_of_step.
    ASSERT_EQ(flipped_at, 3);
    EXPECT_EQ(flow.flip[0], -1);
    EXPECT_EQ(flow.flip[1], 0);
    EXPECT_EQ(flow.flip[2], 0);
    EXPECT_NEAR(flow.h_flip[kFlowXY], 5.07 - 10.0, 1e-12);
    // The cell stays unflipped until pre_exchange.
    EXPECT_NEAR(flow.h[kFlowXY], 5.07, 1e-12);
    const double grad_before = flow.grad_u[kFlowXY];
    sllod_apply_flip(flow);
    ASSERT_TRUE(sllod_refresh(flow));
    flow.flip[0] = 0;
    EXPECT_NEAR(flow.h[kFlowXY], -4.93, 1e-12);
    EXPECT_DOUBLE_EQ(flow.grad_u[kFlowXY], grad_before);
    // update_domain: the next target is the linear tilt shifted by -lx.
    sllod_advance_box(flow, 4);
    EXPECT_NEAR(flow.h[kFlowXY], 4.8 + 0.36 - 10.0, 1e-12);
    EXPECT_FALSE(sllod_flip_pending(flow));
    // Negative shear flips the other way.
    const double hn[6] = {10, 9, 8, 0, 0, -4.95};
    SllodFlow neg = make_flow(hn, -0.01, 1.0, kFlowXY);
    sllod_advance_box(neg, 1);
    EXPECT_EQ(neg.flip[0], 1);
    EXPECT_NEAR(neg.h_flip[kFlowXY], -5.04 + 10.0, 1e-12);
}

TEST(SllodFlow, SllodAdvanceBoxYzFlipMovesXzByXy)
{
    // fix_deform.cpp:1206: a yz flip shifts c by b, so xz moves by xy.
    const double h0[6] = {10, 9, 8, 4.45, 0.3, 1.0};
    SllodFlow flow = make_flow(h0, 0.01, 1.0, kFlowYZ);
    sllod_advance_box(flow, 1); // yz = 4.45 + 0.08 = 4.53 > 4.5
    ASSERT_TRUE(sllod_flip_pending(flow));
    EXPECT_EQ(flow.flip[2], -1);
    EXPECT_EQ(flow.flip[1], 0);
    EXPECT_EQ(flow.flip[0], 0);
    EXPECT_NEAR(flow.h_flip[kFlowYZ], 4.53 - 9.0, 1e-12);
    EXPECT_NEAR(flow.h_flip[4], 0.3 - 1.0, 1e-12);
    EXPECT_EQ(flow.h_flip[kFlowXY], 1.0);
    sllod_apply_flip(flow);
    ASSERT_TRUE(sllod_refresh(flow));
    flow.flip[2] = 0;
    // Later steps keep the flipped xz (no second shift) and continue yz.
    sllod_advance_box(flow, 2);
    EXPECT_NEAR(flow.h[kFlowYZ], 4.45 + 0.16 - 9.0, 1e-12);
    EXPECT_NEAR(flow.h[4], -0.7, 1e-12);
}

TEST(SllodFlow, SllodImageFlipKeepsUnwrappedPositions)
{
    // Domain::image_flip + remap: r + H image is invariant across the flip.
    const double before[6] = {10, 9, 8, 4.6, 0.4, 5.2};
    SllodFlow flow{};
    for (int i = 0; i < 6; ++i)
        flow.h[i] = flow.h_flip[i] = before[i];
    ASSERT_TRUE(sllod_refresh(flow));
    flow.h_flip[kFlowYZ] = 4.6 - 9.0;
    flow.h_flip[4] = 0.4 - 5.2;      // yz flip: xz -= xy
    flow.h_flip[kFlowXY] = 5.2 - 10; // xy flip
    flow.flip[0] = -1;
    flow.flip[1] = 0;
    flow.flip[2] = -1;
    SllodFlow after = flow;
    sllod_apply_flip(after);
    ASSERT_TRUE(sllod_refresh(after));
    const double rows[4][3] = {{1.0, 2.0, 3.0}, {9.5, 8.7, 7.9}, {-0.4, 4.0, 0.2}, {12.0, 3.0, 6.5}};
    const int images[4][3] = {{0, 0, 0}, {1, -2, 3}, {-1, 1, -1}, {2, 0, -3}};
    auto unwrap = [](const double* h, const double* r, const int* n, double* u) {
        u[0] = r[0] + h[0] * n[0] + h[5] * n[1] + h[4] * n[2];
        u[1] = r[1] + h[1] * n[1] + h[3] * n[2];
        u[2] = r[2] + h[2] * n[2];
    };
    int moved = 0;
    for (int a = 0; a < 4; ++a)
    {
        double u0[3];
        double u1[3];
        unwrap(flow.h, rows[a], images[a], u0);
        int n[3] = {images[a][0], images[a][1], images[a][2]};
        sllod_image_flip(n[0], n[1], n[2], flow.flip);
        double x = rows[a][0];
        double y = rows[a][1];
        double z = rows[a][2];
        double vx = 0;
        double vy = 0;
        double vz = 0;
        int shift[3];
        sllod_pbc(x, y, z, vx, vy, vz, after.h, after.h_inv, after.h_rate, shift);
        const double r[3] = {x, y, z};
        for (int d = 0; d < 3; ++d)
        {
            n[d] += shift[d];
            moved += static_cast<int>(n[d] != images[a][d]);
        }
        unwrap(after.h, r, n, u1);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(u1[d], u0[d], 1e-12) << "row " << a << " axis " << d;
    }
    EXPECT_GT(moved, 0);
}

TEST(SllodFlow, SllodVelocityHalfUsesUnscaledLabVelocityForPsllod)
{
    const double h[6] = {8, 8, 8, 0, 0, 0};
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto flow = make_flow(h, .25, .5, axis);
        double v[3] = {2., 2., 2.};
        ATV::md::sllod_velocity_half<true>(flow, .75, 6., 6., 6., v[0], v[1], v[2]);
        // u + a*c - dt/2 Gv = .5 + .75*1.5 - .25*.25*2.
        EXPECT_DOUBLE_EQ(v[axis], 1.5);
    }
}

TEST(SllodFlow, SllodVelocityHalfUsesUnscaledPeculiarVelocity)
{
    // A nonzero yz tilt makes Gxz nonzero even for pure xy deformation.
    const double h[6] = {10, 8, 6, 1.5, 0, 0};
    const auto flow = make_flow(h, .25, .5, kFlowXY);
    double vx = 1.;
    double vy = 2.;
    double vz = -4.;
    ATV::md::sllod_velocity_half(flow, .75, 2., 3., 4., vx, vy, vz);
    double px = 1.;
    double py = 2.;
    double pz = -4.;
    ATV::md::sllod_velocity_half<true>(flow, .75, 2., 3., 4., px, py, pz);
    EXPECT_DOUBLE_EQ(px, vx);
    EXPECT_DOUBLE_EQ(py, vy);
    EXPECT_DOUBLE_EQ(pz, vz);
    // b_x = (3 - 4/4)/4, (Gc)_x = (2 + 4/4)/4.
    EXPECT_DOUBLE_EQ(vx, .5 + .75 * .5 - .25 * .75);
    EXPECT_DOUBLE_EQ(vy, 1.5);
    EXPECT_DOUBLE_EQ(vz, -3.);
}

TEST(SllodFlow, SllodAdvanceBoxDefersFlipAtExactHalfLength)
{
    for (double sign : {-1., 1.})
    {
        const double h[6] = {10, 8, 6, 0, 0, sign * 4.875};
        auto flow = make_flow(h, sign, 1. / 64, kFlowXY);
        sllod_advance_box(flow, 1);
        EXPECT_DOUBLE_EQ(flow.h[kFlowXY], sign * 5);
        EXPECT_FALSE(sllod_flip_pending(flow));
        sllod_advance_box(flow, 2);
        EXPECT_EQ(flow.flip[0], -sign);
    }
}

TEST(SllodFlow, SllodVelocityHalfCouplesDiagonalBeforeScaling)
{
    const double h[6] = {8, 8, 8, 0, 0, 0};
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto flow = make_flow(h, .25, .5, axis);
        double v[3] = {2., 2., 2.};
        ATV::md::sllod_velocity_half(flow, .75, 6., 6., 6., v[0], v[1], v[2]);
        // u = (6 - 4)/4, c = 2 - u, Gc = c/4 along the extending axis.
        for (int j = 0; j < 3; ++j)
            EXPECT_DOUBLE_EQ(v[j], j == axis ? .5 + (.75 - .25 * .25) * 1.5 : 1.5);
    }
}

TEST(SllodFlow, SllodDriftUsesLaboratoryVelocityForEveryDirection)
{
    const double h[6] = {10, 8, 6, 0, 0, 0};
    for (int direction = 0; direction < 6; ++direction)
    {
        const auto flow = make_flow(h, -.25, .5, direction);
        double x = 1.;
        double y = 2.;
        double z = 3.;
        sllod_drift(flow, x, y, z, 2., -1., .5);
        EXPECT_DOUBLE_EQ(x, 2.);
        EXPECT_DOUBLE_EQ(y, 1.5);
        EXPECT_DOUBLE_EQ(z, 3.25);
    }
}
