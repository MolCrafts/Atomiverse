/// @file tests/cpu/gpw/internal/test_mbd_dispersion.cpp
/// @brief Unit tests of cpu/gpw/internal/mbd_dispersion.h: the MBD@rsSCS
///        energy `mbd_rsscs_energy` and energy+force `mbd_rsscs_pbe` at fixed
///        (Hirshfeld-scaled) volumes, and their input admission.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"

#include "support/mbd_trimer.h"
using ATV::cpu::gpw::mbd_rsscs_pbe;
using ATV::cpu::gpw::internal::mbd_rsscs_energy;

namespace
{

constexpr double kAngToBohr = ATV::units::kAngstromInBohr;

std::vector<std::array<double, 3>> water_dimer_bohr()
{
    const double ang[6][3] = {
        {0.000000, 0.000000, 0.000000},  // O
        {0.758602, 0.000000, 0.504284},  // H
        {0.758602, 0.000000, -0.504284}, // H
        {3.000000, 0.000000, 0.000000},  // O
        {3.758602, 0.000000, 0.504284},  // H
        {3.758602, 0.000000, -0.504284}, // H
    };
    std::vector<std::array<double, 3>> pos(6);
    for (int i = 0; i < 6; ++i)
    {
        for (int d = 0; d < 3; ++d)
            pos[static_cast<std::size_t>(i)][d] = ang[i][d] * kAngToBohr;
    }
    return pos;
}

const std::vector<int> kZ = {8, 1, 1, 8, 1, 1};

} // namespace

TEST(MbdDispersion, MbdRsscsPbeEnergyMatchesEnergyPathWithScaledVolumes)
{
    auto pos = water_dimer_bohr();
    const double cell0[3] = {0.0, 0.0, 0.0};
    const std::vector<double> v = {0.74, 0.65, 0.65, 0.72, 0.58, 0.58};
    const auto r = mbd_rsscs_pbe(kZ, pos, cell0, /*periodic=*/false, 0.83, 6.0, v);
    EXPECT_TRUE(std::isfinite(r.energy));
    EXPECT_DOUBLE_EQ(r.energy, mbd_rsscs_energy(kZ, pos, cell0, false, 0.83, 6.0, v));
    EXPECT_LT(r.energy, 0.0);
    // Distinct from free-atom (v=1) water-dimer pin ~ -1.493e-3 Ha.
    EXPECT_GT(r.energy, -1.4e-3);
    EXPECT_LT(r.energy, -0.8e-3);
}

TEST(MbdDispersion, MbdRsscsPbeForcesMatchFiniteDifferenceAtFixedVolumes)
{
    auto pos = water_dimer_bohr();
    const double cell0[3] = {0.0, 0.0, 0.0};
    const std::vector<double> v = {0.74, 0.65, 0.65, 0.72, 0.58, 0.58};
    const auto r = mbd_rsscs_pbe(kZ, pos, cell0, /*periodic=*/false, 0.83, 6.0, v);
    ASSERT_EQ(r.forces.size(), 6u);

    const double h = 1.0e-5;
    double max_err = 0.0;
    double sum[3] = {0.0, 0.0, 0.0};
    auto pos_fd = pos;
    for (std::size_t i = 0; i < 6; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double save = pos_fd[i][d];
            pos_fd[i][d] = save + h;
            const double ep = mbd_rsscs_energy(kZ, pos_fd, cell0, false, 0.83, 6.0, v);
            pos_fd[i][d] = save - h;
            const double em = mbd_rsscs_energy(kZ, pos_fd, cell0, false, 0.83, 6.0, v);
            pos_fd[i][d] = save;
            const double fd = -(ep - em) / (2.0 * h);
            max_err = std::max(max_err, std::abs(fd - r.forces[i][d]));
            sum[d] += r.forces[i][d];
        }
    }
    const double sum_norm = std::sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]);
    std::printf("[Vol F MBD] E=%.6e max|F-F_fd|=%.2e |sum F|=%.2e\n", r.energy, max_err, sum_norm);
    EXPECT_LT(max_err, 1e-6);
    EXPECT_LT(sum_norm, 1e-8);
}

TEST(MbdDispersion, MbdRsscsEnergyRejectsInvalidPhysicalInputs)
{
    const std::vector<int> z{1, 1};
    const std::vector<std::array<double, 3>> pos{{0, 0, 0}, {2, 0, 0}};
    const double cell[3]{8, 8, 8};
    EXPECT_THROW(mbd_rsscs_energy(z, {pos[0]}, cell, false), std::runtime_error);
    EXPECT_THROW(mbd_rsscs_energy(z, pos, cell, false, 0.83, 6.0, {1.0}), std::runtime_error);
    EXPECT_THROW(mbd_rsscs_energy(z, pos, cell, false, 0.83, 6.0, {1.0, 0.0}), std::runtime_error);
    EXPECT_THROW(mbd_rsscs_energy(z, pos, cell, false, std::numeric_limits<double>::infinity()), std::runtime_error);
    auto invalid_pos = pos;
    invalid_pos[0][0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(mbd_rsscs_energy(z, invalid_pos, cell, false), std::runtime_error);
    const int mesh[3]{2, 0, 2};
    EXPECT_THROW(mbd_rsscs_energy(z, pos, cell, true, 0.83, 6.0, {}, mesh), std::runtime_error);
    EXPECT_THROW(mbd_rsscs_energy(z, pos, nullptr, true), std::runtime_error);
}

// The force operation admits inputs through the same energy owner.
TEST(MbdDispersion, MbdRsscsPbeRejectsInvalidPositions)
{
    const std::vector<int> z{1, 1};
    std::vector<std::array<double, 3>> invalid_pos{{0, 0, 0}, {2, 0, 0}};
    const double cell[3]{8, 8, 8};
    invalid_pos[0][0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(mbd_rsscs_pbe(z, invalid_pos, cell, false), std::runtime_error);
}

TEST(MbdDispersion, MbdRsscsEnergyDifferentiatesScreeningAndVolumeScaling)
{
    const std::vector<int> z{8, 1, 1, 8, 1, 1, 8, 1, 1};
    for (const auto& pin : atv_test::Reference::load<std::array<atv_test::MbdTrimer, 2>>("molecular_mbd_forces"))
    {
        ATV::cpu::gpw::internal::MbdDerivatives partials;
        const double energy = mbd_rsscs_energy(z, {pin.xyz.begin(), pin.xyz.end()}, nullptr, false, .83, 6,
                                               {pin.volume.begin(), pin.volume.end()}, nullptr, nullptr, &partials);
        EXPECT_NEAR(energy, pin.energy, 1e-8);
        for (std::size_t i = 0; i < z.size(); ++i)
        {
            EXPECT_NEAR(partials.adjoint[i], pin.adjoint[i], 1e-8);
            for (int d = 0; d < 3; ++d)
            {
                EXPECT_NEAR(-partials.gradient[i][d], pin.fixed[i][d], 1e-8);
                for (const auto& fixed : pin.fixed_fd)
                    EXPECT_NEAR(-partials.gradient[i][d], fixed[i][d], 2e-6);
            }
        }
    }
}

TEST(MbdDispersion, MbdRsscsEnergyRejectsUnstableModesBeforeDifferentiation)
{
    // libMBD 0.16.0 rsscs, beta=.05, a=6, 15 nodes. Half-scale OHH
    // from the first molecular TS dimer in Bohr has three negative modes.
    ATV::cpu::gpw::internal::MbdDerivatives partials;
    EXPECT_THROW(mbd_rsscs_energy({8, 1, 1}, {{0, 0, 0}, {.86, .14, .215}, {-.34, .83, -.23}}, nullptr, false, .05, 6,
                                  {.28265308500306546, .38946966823297374, .3441629368290025}, nullptr, nullptr,
                                  &partials),
                 std::runtime_error);
    EXPECT_TRUE(partials.gradient.empty());
    EXPECT_TRUE(partials.adjoint.empty());
}
