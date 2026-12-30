/// @file tests/cpu/gpw/internal/test_correlation.cpp
/// @brief Unit tests of cpu/gpw/internal/correlation.h on model orbitals.

#include <array>
#include <cmath>
#include <complex>
#include <numbers>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/correlation.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"

namespace
{

using ATV::cpu::gpw::make_uniform_grid;
using namespace ATV::cpu::gpw::internal;
using Cplx = std::complex<double>;

/// Two k points with one occupied and two virtual smooth complex orbitals.
CorrelationOrbitals<Cplx> bloch_model()
{
    CorrelationOrbitals<Cplx> model;
    const double cell[3] = {7.0, 7.0, 7.0};
    model.grid = make_uniform_grid(cell, 12.0);
    model.k_frac = {{-0.25, 0.0, 0.0}, {0.25, 0.0, 0.0}};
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

/// The points k = 0 and 1/2 of a cell, and Γ of the cell doubled along x.
struct Supercell
{
    CorrelationOrbitals<Cplx> mesh;
    CorrelationOrbitals<double> doubled;
};

/// Real orbitals of a crystal: periodic at k = 0, antiperiodic at k = 1/2.
Supercell supercell_model()
{
    constexpr double kLength = 6.0;
    const double cell[3] = {kLength, kLength, kLength};
    Supercell model;
    model.mesh.grid = make_uniform_grid(cell, 40.0);
    model.mesh.k_frac = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}};
    model.doubled.grid = model.mesh.grid;
    model.doubled.grid.n[0] *= 2;
    model.doubled.grid.L[0] *= 2.0;
    model.doubled.k_frac = {{0.0, 0.0, 0.0}};

    const auto orbital = [&](int k, int p, const double r[3]) {
        constexpr double kUnit = 2.0 * std::numbers::pi / kLength;
        const double envelope = std::cos((k * 0.5 + p) * kUnit * r[0] + 0.3 * p + 0.2 * k);
        return envelope * std::exp(std::cos(kUnit * (r[0] - 1.0)) + 0.4 * std::cos(kUnit * (r[1] - 0.3 * p))) *
               (1.0 + 0.5 * p * std::sin(kUnit * r[2] + 0.1 * k)) / std::sqrt(kLength * kLength * kLength);
    };
    const auto energy = [](int k, int p) { return (p == 0 ? -0.4 : 0.2 + 0.3 * p) + 0.03 * k; };
    constexpr int kOrbitals = 3;
    OrbitalChannel<Cplx> mesh;
    OrbitalChannel<double> doubled;
    mesh.n_occ = 1;
    mesh.n_virt = 2;
    doubled.n_occ = 2;
    doubled.n_virt = 4;
    doubled.values.resize(1);
    doubled.energies.resize(1);
    mesh.values.resize(2);
    mesh.energies.resize(2);
    for (int p = 0; p < kOrbitals; ++p)
    {
        for (int k = 0; k < 2; ++k)
        {
            double r[3];
            for (long g = 0; g < model.mesh.grid.npts(); ++g)
            {
                model.mesh.grid.point(g, r);
                mesh.values[k].emplace_back(orbital(k, p, r));
            }
            for (long g = 0; g < model.doubled.grid.npts(); ++g)
            {
                model.doubled.grid.point(g, r);
                doubled.values[0].push_back(orbital(k, p, r) / std::numbers::sqrt2);
            }
            mesh.energies[k].push_back(energy(k, p));
            doubled.energies[0].push_back(energy(k, p));
        }
    }
    model.mesh.channels.push_back(std::move(mesh));
    model.doubled.channels.push_back(std::move(doubled));
    return model;
}

constexpr std::array kTileGrids{std::array{6, 6, 6}, std::array{8, 8, 8}, std::array{16, 16, 8},
                                std::array{15, 15, 15}};
constexpr double kTileLength = 5.0;
const double kTileNorm = 1.0 / (kTileLength * std::sqrt(kTileLength));

/// In a cubic cell of side L, the normalized first harmonic paired with
/// the constant orbital has V = 4π / (L³ |2π/L|²).
constexpr double kHarmonicIntegral = 1.0 / (std::numbers::pi * kTileLength);

template <class T>
CorrelationOrbitals<T> harmonic_model(const std::array<int, 3>& dims)
{
    CorrelationOrbitals<T> model;
    model.k_frac = {{0.0, 0.0, 0.0}};
    for (int d = 0; d < 3; ++d)
    {
        model.grid.n[d] = dims[d];
        model.grid.L[d] = kTileLength;
    }
    auto& channel = model.channels.emplace_back();
    channel.n_occ = 1;
    channel.n_virt = 1;
    channel.energies = {{-0.5, 0.5}};
    auto& values = channel.values.emplace_back(model.grid.npts(), kTileNorm);
    for (long g = 0; g < model.grid.npts(); ++g)
    {
        double r[3];
        model.grid.point(g, r);
        const double angle = 2.0 * std::numbers::pi * r[0] / kTileLength;
        if constexpr (std::is_same_v<T, double>)
        {
            values.push_back(kTileNorm * std::numbers::sqrt2 * std::cos(angle));
        }
        else
        {
            values.push_back(std::polar(kTileNorm, angle + 0.37));
        }
    }
    return model;
}

/// A short second ket panel and a rectangular 35 by 6 spin block.
template <class T>
CorrelationOrbitals<T> spin_panel_model(const std::array<int, 3>& dims)
{
    auto model = harmonic_model<T>(dims);
    auto& channel = model.channels.front();
    auto& values = channel.values.front();
    channel.n_occ = 2;
    channel.n_virt = 3;
    for (int p = 2; p < 12; ++p)
    {
        channel.energies[0].push_back(0.5 + 0.1 * p);
        for (long g = 0; g < model.grid.npts(); ++g)
        {
            const double angle = (0.013 * p + 0.01) * g;
            if constexpr (std::is_same_v<T, double>)
            {
                values.push_back(kTileNorm * std::cos(angle));
            }
            else
            {
                values.push_back(std::polar(kTileNorm, angle + p));
            }
        }
    }
    auto& beta = model.channels.emplace_back(channel);
    beta.n_occ = 5;
    beta.n_virt = 7;
    return model;
}

template <class T>
void check_rpa_harmonic()
{
    const double omega = std::sqrt(1.0 + 4.0 * kHarmonicIntegral);
    for (const auto& dims : kTileGrids)
    {
        SCOPED_TRACE(::testing::PrintToString(dims));
        const auto model = harmonic_model<T>(dims);
        const auto rpa = rpa_energy(model, PairAssembly::stored);
        ASSERT_EQ(rpa.excitations.size(), 1U);
        EXPECT_NEAR(rpa.excitations.front(), omega, 1e-12);
        EXPECT_NEAR(rpa.trace, 1.0 + 2.0 * kHarmonicIntegral, 1e-12);
        EXPECT_NEAR(rpa.correlation, 0.5 * (omega - 1.0 - 2.0 * kHarmonicIntegral), 1e-12);
    }
}

/// A running wave has zero MP2 self-pair integral because the momenta do not sum to zero.
template <class T>
void check_mp2_harmonic()
{
    for (const auto& dims : kTileGrids)
    {
        SCOPED_TRACE(::testing::PrintToString(dims));
        const auto model = harmonic_model<T>(dims);
        const auto mp2 = mp2_energies(model, PairAssembly::stored);
        const double expected = std::is_same_v<T, double> ? -kHarmonicIntegral * kHarmonicIntegral / 2.0 : 0.0;
        EXPECT_NEAR(mp2.opposite_spin, expected, 1e-12);
        EXPECT_EQ(mp2.same_spin, 0.0);
    }
}

template <class T>
void check_mp2_panels()
{
    for (const auto& dims : kTileGrids)
    {
        SCOPED_TRACE(::testing::PrintToString(dims));
        const auto model = spin_panel_model<T>(dims);
        const auto stored = mp2_energies(model, PairAssembly::stored);
        const auto direct = mp2_energies(model, PairAssembly::direct);
        EXPECT_LT(direct.opposite_spin, 0.0);
        EXPECT_LT(direct.same_spin, 0.0);
        EXPECT_NEAR(stored.opposite_spin, direct.opposite_spin, 1e-10);
        EXPECT_NEAR(stored.same_spin, direct.same_spin, 1e-10);
    }
}

template <class T>
void check_rpa_panels()
{
    for (const auto& dims : kTileGrids)
    {
        SCOPED_TRACE(::testing::PrintToString(dims));
        const auto model = spin_panel_model<T>(dims);
        const auto assembled = rpa_energy(model, PairAssembly::stored);
        const auto reference = rpa_energy(model, PairAssembly::direct);
        EXPECT_NEAR(assembled.correlation, reference.correlation, 1e-10);
        EXPECT_NEAR(assembled.trace, reference.trace, 1e-10);
        ASSERT_EQ(assembled.excitations.size(), reference.excitations.size());
        for (std::size_t i = 0; i < reference.excitations.size(); ++i)
            EXPECT_NEAR(assembled.excitations[i], reference.excitations[i], 1e-10);
    }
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

/// Two k points of a cell are Γ of the doubled cell.
TEST(Correlation, EnergyOfAMeshIsTheEnergyOfTheSupercellPerCell)
{
    const auto [mesh, doubled] = supercell_model();
    const Mp2Energies mp2 = mp2_energies(mesh, PairAssembly::stored);
    const Mp2Energies mp2_doubled = mp2_energies(doubled, PairAssembly::stored);
    EXPECT_LT(mp2.opposite_spin, -1e-4);
    EXPECT_LT(mp2.same_spin, -1e-6);
    EXPECT_NEAR(mp2.opposite_spin / (0.5 * mp2_doubled.opposite_spin), 1.0, 1e-8);
    EXPECT_NEAR(mp2.same_spin / (0.5 * mp2_doubled.same_spin), 1.0, 1e-8);
    const RpaEnergy rpa = rpa_energy(mesh, PairAssembly::stored);
    const RpaEnergy rpa_doubled = rpa_energy(doubled, PairAssembly::stored);
    EXPECT_NEAR(rpa.correlation / (0.5 * rpa_doubled.correlation), 1.0, 1e-8);
    ASSERT_EQ(rpa.excitations.size(), rpa_doubled.excitations.size());
    for (std::size_t s = 0; s < rpa.excitations.size(); ++s)
        EXPECT_NEAR(rpa.excitations[s], rpa_doubled.excitations[s], 1e-8);
}

/// A normalized plane wave has constant density. Its exchange with a wave
/// one reciprocal vector away is -4π/(V G²), with itself exactly zero.
TEST(Correlation, QuasiparticlesOmitOnlyThePeriodicZeroMode)
{
    constexpr double length = 7.0;
    constexpr double volume = length * length * length;
    constexpr double wave = 2.0 * std::numbers::pi / length;
    CorrelationOrbitals<Cplx> model;
    const double cell[3] = {length, length, length};
    model.grid = make_uniform_grid(cell, 12.0);
    model.k_frac = {{0.0, 0.0, 0.0}};
    OrbitalChannel<Cplx> channel;
    channel.n_occ = 1;
    channel.n_virt = 1;
    channel.energies = {{-0.5, 0.3, 0.6}};
    channel.values.resize(1);
    for (int p = 0; p < 3; ++p)
    {
        for (long g = 0; g < model.grid.npts(); ++g)
        {
            double r[3];
            model.grid.point(g, r);
            channel.values[0].push_back(std::polar(1.0 / std::sqrt(volume), p * wave * r[0]));
        }
    }
    model.channels.push_back(std::move(channel));
    const std::vector<double> potential(model.grid.npts(), 0.0);
    const auto result = quasiparticles(model, potential, ATV::cpu::gpw::G0W0Exchange::periodic);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.energies[0].size(), 3U);
    EXPECT_NEAR(result.exchange[0][0], 0.0, 1e-12);
    const double first = -4.0 * std::numbers::pi / (volume * wave * wave);
    EXPECT_NEAR(result.exchange[0][1], first, 1e-12);
    EXPECT_NEAR(result.exchange[0][2], first / 4.0, 1e-12);
    model.isolated = true;
    EXPECT_THROW((void)quasiparticles(model, potential, ATV::cpu::gpw::G0W0Exchange::periodic), std::invalid_argument);
}

TEST(Correlation, ReportLevelsPreservesBandIndicesAcrossCrossings)
{
    Quasiparticles levels;
    levels.energies = {{0.2, -0.1, 0.5, 0.3}, {0.2, 0.0, 0.4, 0.1}};
    levels.exchange = levels.xc = std::vector<std::vector<double>>(2, std::vector<double>(4));
    const auto result = report_levels(levels, {{-0.4, -0.3, 0.1, 0.2}, {-0.4, -0.2, 0.3, 0.4}}, 2);
    EXPECT_EQ(result.qp_energy_k_ha, levels.energies);
    EXPECT_EQ(result.direct_k, 1);
    EXPECT_EQ(result.vbm_k, 0);
    EXPECT_EQ(result.vbm_band, 0);
    EXPECT_EQ(result.cbm_k, 1);
    EXPECT_EQ(result.cbm_band, 3);
    EXPECT_NEAR(result.indirect_gap_ev, -0.1 * ATV::units::kHartreeInEv, 1e-12);
    EXPECT_NEAR(result.gap_ev, 0.4 * ATV::units::kHartreeInEv, 1e-12);
}

TEST(Correlation, QuasiparticlesOfAMeshAreThoseOfTheSupercell)
{
    const auto [mesh, doubled] = supercell_model();
    const Quasiparticles levels = quasiparticles(mesh, std::vector<double>(mesh.grid.npts(), -0.3));
    const Quasiparticles expected = quasiparticles(doubled, std::vector<double>(doubled.grid.npts(), -0.3));
    ASSERT_TRUE(levels.converged);
    ASSERT_TRUE(expected.converged);
    for (int k = 0; k < 2; ++k)
    {
        for (int p = 0; p < 3; ++p)
        {
            const int orbital = 2 * p + k;
            EXPECT_LT(levels.exchange[k][p], -1e-3);
            EXPECT_NEAR(levels.exchange[k][p], expected.exchange[0][orbital], 1e-10) << "k " << k << ", orbital " << p;
            EXPECT_NEAR(levels.energies[k][p], expected.energies[0][orbital], 1e-6) << "k " << k << ", orbital " << p;
        }
    }
}

/// Its crystal is not a box: the exchange has no grid.
TEST(Correlation, QuasiparticlesRejectAMeshAcrossTheAxes)
{
    auto model = bloch_model();
    model.k_frac = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}};
    const std::vector<double> v_xc(model.grid.npts(), 0.0);
    EXPECT_THROW((void)quasiparticles(model, v_xc), std::invalid_argument);
}

TEST(Correlation, MeshWithMissingPointsIsRejected)
{
    auto model = bloch_model();
    model.k_frac = {{0.0, 0.0, 0.0}, {0.25, 0.0, 0.0}};
    EXPECT_THROW((void)mp2_energies(model, PairAssembly::stored), std::invalid_argument);
    EXPECT_THROW((void)rpa_energy(model, PairAssembly::stored), std::invalid_argument);
    const std::vector<double> v_xc(model.grid.npts(), 0.0);
    EXPECT_THROW((void)quasiparticles(model, v_xc), std::invalid_argument);
}

/// The interaction of an isolated cell does not see the images.
TEST(Correlation, ScreeningOfAnIsolatedCellIgnoresTheBoxSize)
{
    const auto levels = [](double length) {
        CorrelationOrbitals<double> model;
        const double cell[3] = {length, length, length};
        model.grid = make_uniform_grid(cell, 60.0);
        model.isolated = true;
        model.k_frac = {{0.0, 0.0, 0.0}};
        // An s and a p Gaussian: their pair density is a dipole.
        OrbitalChannel<double> channel;
        channel.n_occ = 1;
        channel.n_virt = 1;
        channel.energies = {{-0.5, 0.3}};
        channel.values.resize(1);
        for (int p = 0; p < 2; ++p)
        {
            for (long g = 0; g < model.grid.npts(); ++g)
            {
                double r[3];
                model.grid.point(g, r);
                double distance2 = 0.0;
                for (double& x : r)
                {
                    x -= 0.5 * length;
                    distance2 += x * x;
                }
                const double s = std::pow(std::numbers::pi, -0.75) * std::exp(-0.5 * distance2);
                channel.values[0].push_back(p == 0 ? s : std::numbers::sqrt2 * r[0] * s);
            }
        }
        model.channels.push_back(std::move(channel));
        const std::vector<double> none(model.grid.npts(), 0.0);
        return quasiparticles(model, none).energies[0];
    };
    const auto small = levels(9.0);
    const auto large = levels(12.0);
    EXPECT_NEAR(small[0], large[0], 1e-5);
    EXPECT_NEAR(small[1], large[1], 1e-5);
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

TEST(Correlation, RpaEnergyMatchesHarmonicOnRealGridTiles) { check_rpa_harmonic<double>(); }
TEST(Correlation, RpaEnergyMatchesHarmonicOnComplexGridTiles) { check_rpa_harmonic<Cplx>(); }

TEST(Correlation, Mp2EnergiesMatchHarmonicOnRealGridTiles) { check_mp2_harmonic<double>(); }
TEST(Correlation, Mp2EnergiesMatchHarmonicOnComplexGridTiles) { check_mp2_harmonic<Cplx>(); }

TEST(Correlation, Mp2EnergiesMatchDirectOnRealGridTiles) { check_mp2_panels<double>(); }
TEST(Correlation, Mp2EnergiesMatchDirectOnComplexGridTiles) { check_mp2_panels<Cplx>(); }

TEST(Correlation, RpaEnergyMatchesDirectOnRealGridTiles) { check_rpa_panels<double>(); }
TEST(Correlation, RpaEnergyMatchesDirectOnComplexGridTiles) { check_rpa_panels<Cplx>(); }

TEST(Correlation, RpaEnergyRejectsOversizedStoredGrid)
{
    // The grid stride must fit a BLAS integer before any potentials are allocated.
    auto model = gamma_model(1);
    model.grid.n[0] = 1 << 21;
    model.grid.n[1] = 1 << 20;
    model.grid.n[2] = 1 << 20;
    EXPECT_THROW(rpa_energy(model, PairAssembly::stored), std::overflow_error);
}

TEST(Correlation, RpaEnergyRejectsVanishingGap)
{
    auto model = gamma_model(1);
    model.channels[0].energies[0][1] = model.channels[0].energies[0][0];
    EXPECT_THROW((void)rpa_energy(model, PairAssembly::stored), std::runtime_error);
}
