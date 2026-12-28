/// @file tests/cpu/gpw/internal/test_correlation.cpp
/// @brief Unit tests of cpu/gpw/internal/correlation.h on model orbitals.

#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/correlation.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"

namespace
{

using ATV::cpu::gpw::make_uniform_grid;
using ATV::cpu::gpw::UniformGrid;
using namespace ATV::cpu::gpw::internal;
using Cplx = std::complex<double>;

/// Two k points with one occupied and two virtual smooth complex orbitals.
CorrelationOrbitals<Cplx> bloch_model()
{
    CorrelationOrbitals<Cplx> model;
    const double cell[3] = {7.0, 7.0, 7.0};
    model.grid = make_uniform_grid(cell, 12.0);
    model.k_frac = {{-0.25, 0.0, 0.0}, {0.25, 0.0, 0.0}};
    model.k_weights = {0.5, 0.5};
    OrbitalChannel<Cplx> channel;
    channel.n_occ = 1;
    channel.n_virt = 1;
    for (int k = 0; k < 2; ++k)
    {
        std::vector<Cplx> values;
        for (int p = 0; p < 3; ++p)
        {
            const std::array<double, 3> center{7.0 * (0.35 + 0.1 * p + 0.05 * k), 7.0 * (0.45 + 0.05 * p),
                                               7.0 * (0.55 - 0.08 * p)};
            const std::array<double, 3> wave{0.4 + 0.2 * p - 0.3 * k, -0.25 * p, 0.15 + k};
            for (long g = 0; g < model.grid.npts(); ++g)
            {
                double r[3];
                model.grid.point(g, r);
                double distance2 = 0.0;
                double phase = 0.0;
                for (int d = 0; d < 3; ++d)
                {
                    distance2 += (r[d] - center[d]) * (r[d] - center[d]);
                    phase += wave[d] * r[d];
                }
                values.push_back(std::polar(std::exp(-distance2 / (2.0 * (1.2 + 0.3 * p))), phase));
            }
        }
        channel.values.push_back(std::move(values));
        channel.energies.push_back({-0.45 - 0.02 * k, 0.15 + 0.01 * k, 0.42});
    }
    model.channels.push_back(std::move(channel));
    return model;
}

void multiply_by_phase(OrbitalChannel<Cplx>& channel, int k, int p, double angle)
{
    const std::size_t npts = channel.values[k].size() / channel.energies[k].size();
    for (std::size_t g = p * npts; g < (p + 1) * npts; ++g)
        channel.values[k][g] *= std::polar(1.0, angle);
}

void expect_near(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b)
{
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t k = 0; k < a.size(); ++k)
    {
        ASSERT_EQ(a[k].size(), b[k].size());
        for (std::size_t p = 0; p < a[k].size(); ++p)
            EXPECT_NEAR(a[k][p], b[k][p], 1e-10) << "k " << k << ", orbital " << p;
    }
}

/// One occupied and @p n_virt virtual plane-wave-like orbitals at Γ.
CorrelationOrbitals<double> gamma_model(int n_virt)
{
    CorrelationOrbitals<double> model;
    const double cell[3] = {5.0, 5.0, 5.0};
    model.grid = make_uniform_grid(cell, 12.0);
    model.k_frac = {{0.0, 0.0, 0.0}};
    model.k_weights = {1.0};
    const auto npts = static_cast<std::size_t>(model.grid.npts());
    OrbitalChannel<double> channel;
    channel.n_occ = 1;
    channel.n_virt = n_virt;
    std::vector<double> values(npts, 0.1);
    std::vector<double> energies{-0.5};
    for (int a = 0; a < n_virt; ++a)
    {
        for (std::size_t g = 0; g < npts; ++g)
            values.push_back(0.1 * std::sin(0.123 * static_cast<double>(a * npts + g)));
        energies.push_back(0.5 + 0.01 * a);
    }
    channel.values.push_back(std::move(values));
    channel.energies.push_back(std::move(energies));
    model.channels.push_back(std::move(channel));
    return model;
}

} // namespace

/// A diagonalizer returns every eigenvector up to a phase.
TEST(Correlation, QuasiparticlesIgnoreOrbitalPhases)
{
    auto model = bloch_model();
    model.channels.push_back(model.channels.front());
    const std::vector<double> v_xc(model.grid.npts(), -0.3);
    const Quasiparticles reference = quasiparticles(model, v_xc);
    multiply_by_phase(model.channels[0], 0, 0, 0.7);
    multiply_by_phase(model.channels[0], 0, 2, 2.1);
    multiply_by_phase(model.channels[0], 1, 0, -1.3);
    multiply_by_phase(model.channels[0], 1, 1, 2.9);
    multiply_by_phase(model.channels[1], 0, 1, -0.4);
    multiply_by_phase(model.channels[1], 1, 0, 1.9);
    const Quasiparticles changed = quasiparticles(model, v_xc);
    ASSERT_TRUE(reference.converged);
    ASSERT_TRUE(changed.converged);
    expect_near(reference.exchange, changed.exchange);
    expect_near(reference.energies, changed.energies);
    // Exchange with a positive interaction lowers every orbital.
    for (const auto& levels : reference.exchange)
    {
        for (const double level : levels)
            EXPECT_LE(level, 0.0);
    }
}

TEST(Correlation, TwoEqualSpinsEqualTheClosedShell)
{
    const auto closed = bloch_model();
    auto open = closed;
    open.channels.push_back(closed.channels.front());
    multiply_by_phase(open.channels[1], 1, 2, 1.1);

    const Mp2Energies mp2 = mp2_energies(closed, PairAssembly::stored);
    const Mp2Energies ump2 = mp2_energies(open, PairAssembly::stored);
    EXPECT_LT(mp2.same_spin, -1e-6); // electrons at two k points
    EXPECT_NEAR(ump2.same_spin / mp2.same_spin, 1.0, 1e-10);
    EXPECT_NEAR(ump2.opposite_spin / mp2.opposite_spin, 1.0, 1e-10);
    EXPECT_NEAR(rpa_energy(open, PairAssembly::stored).correlation,
                rpa_energy(closed, PairAssembly::stored).correlation, 1e-10);
    const std::vector<double> v_xc(closed.grid.npts(), -0.3);
    expect_near(quasiparticles(open, v_xc).energies, quasiparticles(closed, v_xc).energies);
}

TEST(Correlation, EmptySpinChannelAddsNothing)
{
    auto model = bloch_model();
    model.channels.push_back(model.channels.front());
    model.channels[1].n_occ = 0;
    const std::vector<double> v_xc(model.grid.npts(), -0.3);
    EXPECT_EQ(mp2_energies(model, PairAssembly::stored).opposite_spin, 0.0);
    EXPECT_LT(rpa_energy(model, PairAssembly::stored).correlation, 0.0);
    EXPECT_TRUE(quasiparticles(model, v_xc).converged);
}

/// One pair has the excitation energy √(D (D + 4 V)).
TEST(Correlation, RpaEnergyOfOnePairMatchesThePlasmonFormula)
{
    const auto model = gamma_model(1);
    const double* i = model.channels[0].orbital(0, 0);
    const double* a = model.channels[0].orbital(0, 1);
    std::vector<double> rho(model.grid.npts());
    for (std::size_t g = 0; g < rho.size(); ++g)
        rho[g] = i[g] * a[g];
    const double v = 2.0 * ATV::cpu::gpw::solve_poisson(model.grid, rho).e_hartree;
    const double omega = std::sqrt(1.0 + 4.0 * v);

    const RpaEnergy rpa = rpa_energy(model, PairAssembly::stored);
    ASSERT_EQ(rpa.excitations.size(), 1U);
    EXPECT_NEAR(rpa.excitations[0], omega, 1e-12);
    EXPECT_NEAR(rpa.trace, 1.0 + 2.0 * v, 1e-12);
    EXPECT_NEAR(rpa.correlation, 0.5 * (omega - 1.0 - 2.0 * v), 1e-12);
    const Mp2Energies mp2 = mp2_energies(model, PairAssembly::stored);
    EXPECT_NEAR(mp2.opposite_spin, -v * v / 2.0, 1e-12);
    EXPECT_EQ(mp2.same_spin, 0.0);
}

/// 35 pairs do not fit in one block of the stored assembly.
TEST(Correlation, StoredAndDirectAssemblyAgree)
{
    auto model = gamma_model(35);
    for (const bool isolated : {false, true})
    {
        model.isolated = isolated;
        const Mp2Energies stored = mp2_energies(model, PairAssembly::stored);
        const Mp2Energies direct = mp2_energies(model, PairAssembly::direct);
        EXPECT_LT(stored.opposite_spin, 0.0);
        EXPECT_NEAR(stored.opposite_spin, direct.opposite_spin, 1e-10);
        EXPECT_NEAR(stored.same_spin, direct.same_spin, 1e-10);
        EXPECT_NEAR(rpa_energy(model, PairAssembly::stored).correlation,
                    rpa_energy(model, PairAssembly::direct).correlation, 1e-10);
    }
}

TEST(Correlation, RpaEnergyRejectsVanishingGap)
{
    auto model = gamma_model(1);
    model.channels[0].energies[0][1] = model.channels[0].energies[0][0];
    EXPECT_THROW((void)rpa_energy(model, PairAssembly::stored), std::runtime_error);
}
