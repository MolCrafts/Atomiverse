/// @file tests/cpu/planewave/internal/test_xc_builder.cpp
/// @brief Unit tests of `cpu::pw::internal::XCBuilder`
///        (cpu/planewave/internal/xc_builder.h): XC energy, potential and
///        virial of `step` / `step_spin`, and the linear `response`, on fixed
///        Fourier fields only (no SCF, no public stress calls). Oracles are
///        independent analytic Fourier interpolation and direct quadrature at
///        the builder's padded shape (`xc_quadrature_dimension`).
#include "atomiverse/cpu/planewave/internal/xc_builder.h"
#include "atomiverse/cpu/planewave/internal/xc_quadrature.h"
#include "atomiverse/cpu/planewave/pw.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

using namespace ATV;
using namespace ATV::cpu::pw::internal;
using Complex = std::complex<AccReal>;

namespace
{
constexpr cpu::xc::XCType kFunctionals[] = {
    cpu::xc::XCType::LSDA, cpu::xc::XCType::PBE,     cpu::xc::XCType::PBEsol, cpu::xc::XCType::RevPBE,
    cpu::xc::XCType::RPBE, cpu::xc::XCType::PW86PBE, cpu::xc::XCType::PZ81,   cpu::xc::XCType::SlaterPW92};

// ---- Orthorhombic 8x6x4 grid with five modes (energy, adjoint, response).
void configure(PWWorkspace& ws, GVectorList& modes, int spin, double scale = 1.0)
{
    ws.fft_nx = 8;
    ws.fft_ny = 6;
    ws.fft_nz = 4;
    ws.nr = 8 * 6 * 4;
    ws.nc = 5 * 6 * 4;
    ws.fft = std::make_unique<FFTPlan3D>(8, 6, 4);
    ws.omega = 6 * 7 * 8 * scale * scale * scale;
    ws.nspin = spin;
    modes = GVectorList{};
    constexpr int miller[5][3] = {{0, 0, 0}, {3, 0, 0}, {-3, 0, 0}, {0, 2, 1}, {0, -2, -1}};
    const double lengths[3] = {6 * scale, 7 * scale, 8 * scale};
    for (const auto& mode : miller)
    {
        modes.h.push_back(mode[0]);
        modes.k.push_back(mode[1]);
        modes.l.push_back(mode[2]);
        modes.g.emplace_back(2 * M_PI * mode[0] / lengths[0], 2 * M_PI * mode[1] / lengths[1],
                             2 * M_PI * mode[2] / lengths[2]);
    }
    ws.n_g = 5;
    ws.gvec = &modes;
    ws.rho_G = xt::xarray<Complex>{.04, Complex(.003, .001), Complex(.003, -.001), Complex(.002, -.0007),
                                   Complex(.002, .0007)};
    ws.V_xc_G = xt::zeros<Complex>({5});
    if (spin == 2)
    {
        ws.rho_spin_G.resize(2);
        ws.rho_spin_G[0] = .6 * ws.rho_G;
        ws.rho_spin_G[1] = .4 * ws.rho_G;
    }
}

// Independent analytic Fourier interpolation/gradient and direct trapezoid
// integration. Uses current Cartesian G vectors, not the builder's FFT map.
double quadrature_energy(const PWWorkspace& ws, cpu::xc::XCType type, bool predictor = false)
{
    const auto pad = [type, predictor](int n) {
        return cpu::xc::is_gga(type) && !predictor ? 3 * n : 2 * ((3 * n + 3) / 4);
    };
    const int nx = pad(ws.fft_nx);
    const int ny = pad(ws.fft_ny);
    const int nz = pad(ws.fft_nz);
    const auto& gv = *ws.gvec;
    double energy = 0;
    for (int z = 0; z < nz; ++z)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
            {
                double rho[2] = {0, 0};
                double grad[2][3]{};
                for (int spin = 0; spin < 2; ++spin)
                {
                    for (int g = 0; g < ws.n_g; ++g)
                    {
                        const auto coefficient = ws.nspin == 2 ? ws.rho_spin_G[spin][g] : .5 * ws.rho_G[g];
                        const double phase =
                            2 * M_PI *
                            (static_cast<double>(gv.h[g]) * x / nx + static_cast<double>(gv.k[g]) * y / ny +
                             static_cast<double>(gv.l[g]) * z / nz);
                        const auto value = coefficient * std::exp(Complex(0, phase));
                        rho[spin] += value.real();
                        for (int axis = 0; axis < 3; ++axis)
                            grad[spin][axis] += (Complex(0, gv.g[g][axis]) * value).real();
                    }
                }
                double aa = 0;
                double ab = 0;
                double bb = 0;
                for (int axis = 0; axis < 3; ++axis)
                {
                    aa += grad[0][axis] * grad[0][axis];
                    ab += grad[0][axis] * grad[1][axis];
                    bb += grad[1][axis] * grad[1][axis];
                }
                const double alpha = std::max(rho[0], 0.0);
                const double beta = std::max(rho[1], 0.0);
                if (alpha + beta < 1e-12)
                    continue;
                const auto point = cpu::xc::evaluate_xc(type, alpha, beta, aa, ab, bb);
                energy += point.energy_density;
                if (type == cpu::xc::XCType::LSDA || type == cpu::xc::XCType::PZ81)
                    energy += (rho[0] - alpha) * point.vrho_alpha + (rho[1] - beta) * point.vrho_beta;
            }
        }
    }
    return energy * ws.omega / (nx * ny * nz);
}

void expect_base_interpolation(const PWWorkspace& ws, const xt::xarray<Complex>& coefficients,
                               const xt::xarray<AccReal>& actual)
{
    ASSERT_EQ(actual.size(), static_cast<std::size_t>(ws.nr));
    const auto& gv = *ws.gvec;
    for (int z = 0; z < ws.fft_nz; ++z)
    {
        for (int y = 0; y < ws.fft_ny; ++y)
        {
            for (int x = 0; x < ws.fft_nx; ++x)
            {
                Complex value{};
                for (int g = 0; g < ws.n_g; ++g)
                {
                    const double phase =
                        2 * M_PI *
                        (static_cast<double>(gv.h[g]) * x / ws.fft_nx + static_cast<double>(gv.k[g]) * y / ws.fft_ny +
                         static_cast<double>(gv.l[g]) * z / ws.fft_nz);
                    value += coefficients[g] * std::exp(Complex(0, phase));
                }
                const int at = x + ws.fft_nx * (y + ws.fft_ny * z);
                EXPECT_NEAR(actual[at], value.real(), 2e-12);
            }
        }
    }
}

void expect_energy_adjoint(PWWorkspace& ws, XCBuilder& builder, cpu::xc::XCType type = cpu::xc::XCType::PBE)
{
    xt::xarray<Complex> direction = xt::zeros<Complex>({static_cast<std::size_t>(ws.n_g)});
    for (int g = 0; g < ws.n_g; ++g)
    {
        const auto& gv = *ws.gvec;
        const int magnitude = std::abs(gv.h[g]) + std::abs(gv.k[g]) + std::abs(gv.l[g]);
        const int signed_index = gv.h[g] + gv.k[g] + gv.l[g];
        direction[g] = magnitude == 0 ? Complex(.13, 0) : Complex(.2 / magnitude, -.11 * signed_index / magnitude);
    }
    const auto base = ws.rho_G;
    const auto spins = ws.rho_spin_G;
    if (ws.nspin == 2)
    {
        builder.step_spin(ws, type);
    }
    else
    {
        builder.step(ws, type);
    }
    EXPECT_NEAR(ws.E_xc, quadrature_energy(ws, type), 2e-11);
    double expected = 0;
    double spin_integral = 0;
    for (int g = 0; g < ws.n_g; ++g)
    {
        if (ws.nspin == 1)
        {
            expected += (std::conj(direction[g]) * ws.V_xc_G[g]).real();
        }
        else
        {
            for (int spin = 0; spin < 2; ++spin)
            {
                const double weight = spin == 0 ? .7 : -.3;
                expected += weight * (std::conj(direction[g]) * ws.V_xc_spin_G[spin][g]).real();
                spin_integral += (std::conj(spins[spin][g]) * ws.V_xc_spin_G[spin][g]).real();
            }
        }
    }
    if (ws.nspin == 2)
    {
        EXPECT_NEAR(ws.e_xc_int_spin, ws.omega * spin_integral, 2e-11);
        for (int spin = 0; spin < 2; ++spin)
            expect_base_interpolation(ws, ws.V_xc_spin_G[spin], ws.V_xc_spin_r[spin]);
    }
    else
    {
        expect_base_interpolation(ws, ws.V_xc_G, ws.V_xc_r);
    }
    constexpr double h = 1e-6;
    double energies[2];
    for (int sign = 0; sign < 2; ++sign)
    {
        const double delta = sign == 0 ? h : -h;
        if (ws.nspin == 1)
        {
            ws.rho_G = base + delta * direction;
            builder.step(ws, type);
        }
        else
        {
            ws.rho_spin_G[0] = spins[0] + .7 * delta * direction;
            ws.rho_spin_G[1] = spins[1] - .3 * delta * direction;
            ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
            builder.step_spin(ws, type);
        }
        energies[sign] = ws.E_xc;
    }
    EXPECT_NEAR((energies[0] - energies[1]) / (2 * h), ws.omega * expected, 2e-7);
    ws.rho_G = base;
    ws.rho_spin_G = spins;
}

void expect_fused_response(PWWorkspace& ws, XCBuilder& response, cpu::xc::XCType type,
                           bool cross_density_cutoff = false)
{
    const int channels = ws.nspin;
    const auto total = ws.rho_G;
    const auto spin = ws.rho_spin_G;
    std::array<std::vector<Complex>, 2> reference;
    std::array<std::vector<Complex>, 2> variation;
    for (int s = 0; s < channels; ++s)
    {
        const auto& rho = channels == 1 ? total : spin[s];
        reference[s].assign(rho.begin(), rho.end());
        variation[s].resize(rho.size());
        for (int g = 0; g < ws.n_g; ++g)
        {
            const auto phase = ws.gvec->h[g] + ws.gvec->k[g] - ws.gvec->l[g];
            variation[s][g] = rho[g] * Complex(s == 0 ? .11 : -.23, .07 * phase);
            if (cross_density_cutoff)
                variation[s][g] = phase == 0 && ws.gvec->g[g].norm_squared() == 0 ? Complex(2e-10, 0) : Complex(0, 0);
        }
    }
    constexpr double epsilon = 1e-3;
    XCBuilder full;
    full.prepare(ws);
    std::array<std::array<std::vector<AccReal>, 2>, 2> complete;
    for (int sign = 0; sign < 2; ++sign)
    {
        const double displacement = sign == 0 ? epsilon : -epsilon;
        for (int s = 0; s < channels; ++s)
        {
            auto& rho = channels == 1 ? ws.rho_G : ws.rho_spin_G[s];
            for (int g = 0; g < ws.n_g; ++g)
                rho[g] = reference[s][g] + displacement * variation[s][g];
        }
        if (channels == 1)
        {
            full.step(ws, type);
        }
        else
        {
            ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
            full.step_spin(ws, type);
        }
        for (int s = 0; s < channels; ++s)
        {
            const auto& v = channels == 1 ? ws.V_xc_r : ws.V_xc_spin_r[s];
            complete[sign][s].assign(v.begin(), v.end());
        }
    }
    ws.rho_G = total;
    ws.rho_spin_G = spin;
    if (channels == 1)
    {
        full.step(ws, type);
    }
    else
    {
        full.step_spin(ws, type);
    }
    const auto potential = ws.V_xc_G;
    const auto spin_potential = ws.V_xc_spin_G;
    const auto coarse_potential = ws.V_xc_r;
    auto* const coarse_spin_potential = ws.V_xc_spin_r;
    const auto energy = ws.E_xc;
    const auto double_counting = ws.e_xc_int_spin;
    std::array<std::vector<AccReal>, 2> actual;
    std::array<XCBuilder::ResponseChannel, 2> fields;
    for (int s = 0; s < channels; ++s)
    {
        actual[s].resize(ws.nr);
        fields[s] = {reference[s], variation[s], actual[s]};
    }
    response.response(ws, type, std::span<const XCBuilder::ResponseChannel>(fields).first(channels), epsilon);
    for (int s = 0; s < channels; ++s)
    {
        for (int i = 0; i < ws.nr; ++i)
            EXPECT_NEAR(actual[s][i], (complete[0][s][i] - complete[1][s][i]) / (2 * epsilon), 5e-10);
    }
    EXPECT_DOUBLE_EQ(ws.E_xc, energy);
    EXPECT_DOUBLE_EQ(ws.e_xc_int_spin, double_counting);
    EXPECT_TRUE(std::equal(total.begin(), total.end(), ws.rho_G.begin()));
    EXPECT_TRUE(std::equal(potential.begin(), potential.end(), ws.V_xc_G.begin()));
    EXPECT_TRUE(std::equal(coarse_potential.begin(), coarse_potential.end(), ws.V_xc_r.begin()));
    for (int s = 0; s < (channels == 2 ? 2 : 0); ++s)
    {
        EXPECT_TRUE(std::equal(spin[s].begin(), spin[s].end(), ws.rho_spin_G[s].begin()));
        EXPECT_TRUE(std::equal(spin_potential[s].begin(), spin_potential[s].end(), ws.V_xc_spin_G[s].begin()));
        EXPECT_TRUE(
            std::equal(coarse_spin_potential[s].begin(), coarse_spin_potential[s].end(), ws.V_xc_spin_r[s].begin()));
    }
}

// ---- Uniform density on a 28^3 grid: one admitted point, zero gradients.
// The integral is exactly volume times one XC point value; the bound is a
// few rounding errors of that single value.
void constant_potential(const xt::xarray<AccReal>& values, AccReal expected)
{
    bool finite = true;
    AccReal maximum_error = 0;
    for (const auto value : values)
    {
        finite = finite && std::isfinite(value);
        maximum_error = std::max(maximum_error, std::abs(value - expected));
    }
    EXPECT_TRUE(finite);
    EXPECT_LE(maximum_error, 1e-11);
}

void expect_uniform_single_point(cpu::xc::XCType xc, bool spin)
{
    GVectorList modes;
    PWWorkspace ws;
    ws.fft_nx = ws.fft_ny = ws.fft_nz = 28;
    ws.fft = std::make_unique<FFTPlan3D>(28, 28, 28);
    ws.nr = ws.fft->nr();
    ws.nc = ws.fft->nc();
    ws.nspin = spin ? 2 : 1;
    ws.omega = 1000;
    modes.g = {{0, 0, 0}};
    modes.h = modes.k = modes.l = {0};
    modes.ekin = {0};
    modes.nx = modes.ny = modes.nz = 28;
    ws.gvec = &modes;
    ws.n_g = 1;
    ws.rho_G = xt::xarray<std::complex<AccReal>>{std::complex<AccReal>{.05, 0}};
    const AccReal alpha = spin ? .037 : .025;
    const AccReal beta = spin ? .013 : .025;
    if (spin)
    {
        ws.rho_spin_G.resize(2);
        ws.rho_spin_G[0] = xt::xarray<std::complex<AccReal>>{std::complex<AccReal>{alpha, 0}};
        ws.rho_spin_G[1] = xt::xarray<std::complex<AccReal>>{std::complex<AccReal>{beta, 0}};
    }
    // One admitted positive-density point, with exactly zero gradients.
    const auto point = cpu::xc::evaluate_xc(xc, alpha, beta, 0, 0, 0);
    const AccReal exact_integral = ws.omega * point.energy_density;
    const AccReal bound =
        8 * std::numeric_limits<AccReal>::epsilon() * std::max(static_cast<AccReal>(1), std::abs(exact_integral));
    XCBuilder builder;
    builder.prepare(ws); // Retain its existing automatic padded quadrature.
    if (spin)
    {
        builder.step_spin(ws, xc);
    }
    else
    {
        builder.step(ws, xc);
    }
    ASSERT_TRUE(std::isfinite(ws.E_xc));
    EXPECT_LE(std::abs(ws.E_xc - exact_integral), bound)
        << "actual=" << ws.E_xc << " single-point integral=" << exact_integral;
    if (spin)
    {
        ASSERT_EQ(ws.V_xc_spin_G.size(), 2u);
        for (int channel = 0; channel < 2; ++channel)
        {
            const auto expected = channel ? point.vrho_beta : point.vrho_alpha;
            ASSERT_EQ(ws.V_xc_spin_r[channel].size(), static_cast<std::size_t>(ws.nr));
            constant_potential(ws.V_xc_spin_r[channel], expected);
            ASSERT_EQ(ws.V_xc_spin_G[channel].size(), 1u);
            EXPECT_NEAR(ws.V_xc_spin_G[channel][0].real(), expected, 1e-11);
            EXPECT_NEAR(ws.V_xc_spin_G[channel][0].imag(), 0, 1e-11);
        }
    }
    else
    {
        ASSERT_EQ(ws.V_xc_r.size(), static_cast<std::size_t>(ws.nr));
        constant_potential(ws.V_xc_r, point.vrho_alpha);
        ASSERT_EQ(ws.V_xc_G.size(), 1u);
        EXPECT_NEAR(ws.V_xc_G[0].real(), point.vrho_alpha, 1e-11);
        EXPECT_NEAR(ws.V_xc_G[0].imag(), 0, 1e-11);
    }
}

// ---- Triclinic 6^3 grid with nine modes (virial).
constexpr double pi = std::numbers::pi;
constexpr int kVoigtRow[6] = {0, 1, 2, 0, 0, 1}, kVoigtCol[6] = {0, 1, 2, 1, 2, 2};
Mat3 cell()
{
    Mat3 h;
    h(0, 0) = 6;
    h(1, 1) = 5;
    h(2, 2) = 4;
    h(0, 1) = .4;
    h(0, 2) = .2;
    h(1, 2) = .3;
    return h;
}
void configure_triclinic(PWWorkspace& ws, GVectorList& modes, int spin, bool clipped, bool uniform = false)
{
    ws.fft_nx = ws.fft_ny = ws.fft_nz = 6;
    ws.nr = 216;
    ws.nc = 4 * 6 * 6;
    ws.fft = std::make_unique<FFTPlan3D>(6, 6, 6);
    ws.nspin = spin;
    ws.omega = cell().det();
    const auto reciprocal = cell().inverse().transpose() * (2 * pi);
    constexpr int miller[5][3] = {{0, 0, 0}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1}, {2, -1, 1}};
    constexpr Complex alpha[5] = {{.04, 0}, {.006, .002}, {-.004, .001}, {.002, -.001}, {.0015, .0007}};
    constexpr Complex beta[5] = {{.03, 0}, {-.004, -.002}, {.003, -.001}, {.002, .001}, {-.001, .0005}};
    std::vector<Complex> ca;
    std::vector<Complex> cb;
    for (int m = 0; m < 5; ++m)
    {
        for (int sign : {1, -1})
        {
            if (m == 0 && sign < 0)
                continue;
            const auto& n = miller[m];
            modes.h.push_back(sign * n[0]);
            modes.k.push_back(sign * n[1]);
            modes.l.push_back(sign * n[2]);
            modes.g.push_back(reciprocal * Vec3{static_cast<double>(sign * n[0]), static_cast<double>(sign * n[1]),
                                                static_cast<double>(sign * n[2])});
            ca.push_back(sign > 0 ? alpha[m] : std::conj(alpha[m]));
            cb.push_back(sign > 0 ? beta[m] : std::conj(beta[m]));
            if (m == 0 && clipped)
                cb.back() = .003;
            if (uniform && m != 0)
            {
                ca.back() = cb.back() = 0;
            }
        }
    }
    ws.n_g = static_cast<int>(ca.size());
    ws.gvec = &modes;
    ws.rho_G = xt::zeros<Complex>({ca.size()});
    ws.V_xc_G = xt::zeros<Complex>({ca.size()});
    for (std::size_t g = 0; g < ca.size(); ++g)
        ws.rho_G[g] = ca[g] + cb[g];
    if (spin == 2)
    {
        ws.rho_spin_G.resize(2);
        for (auto& c : ws.rho_spin_G)
            c = xt::zeros<Complex>({ca.size()});
        for (std::size_t g = 0; g < ca.size(); ++g)
        {
            ws.rho_spin_G[0][g] = ca[g];
            ws.rho_spin_G[1][g] = cb[g];
        }
    }
}
void evaluate_step(PWWorkspace& ws, XCBuilder& builder, cpu::xc::XCType xc)
{
    if (ws.nspin == 2)
    {
        builder.step_spin(ws, xc);
    }
    else
    {
        builder.step(ws, xc);
    }
}
struct Oracle
{
    double energy = 0, min_cross = 0, max_clipped_flux = 0;
    int clipped_points = 0;
};
struct SpinPoint
{
    std::array<double, 2> rho{};
    std::array<std::array<double, 3>, 2> grad{};
};
// Spin densities and gradients at fractional position r.
SpinPoint fourier_sum(const PWWorkspace& ws, const Vec3& r, bool gga)
{
    SpinPoint out;
    const auto& gv = *ws.gvec;
    for (int s = 0; s < 2; ++s)
    {
        for (int g = 0; g < ws.n_g; ++g)
        {
            const auto c = ws.nspin == 2 ? ws.rho_spin_G[s][g] : .5 * ws.rho_G[g];
            const double phase = 2 * pi * (gv.h[g] * r[0] + gv.k[g] * r[1] + gv.l[g] * r[2]);
            const auto value = c * std::exp(Complex(0, phase));
            out.rho[s] += value.real();
            if (gga)
            {
                for (int d = 0; d < 3; ++d)
                    out.grad[s][d] += (Complex(0, gv.g[g][d]) * value).real();
            }
        }
    }
    return out;
}
// Independent direct Fourier quadrature at the exact existing padded shape.
// Only the existing point energy/derivatives are called; no builder FFT map.
Oracle direct_quadrature(const PWWorkspace& ws, cpu::xc::XCType xc)
{
    const bool gga = cpu::xc::is_gga(xc);
    const int nx = xc_quadrature_dimension(ws.fft_nx, gga, *ws.gvec);
    const int ny = xc_quadrature_dimension(ws.fft_ny, gga, *ws.gvec);
    const int nz = xc_quadrature_dimension(ws.fft_nz, gga, *ws.gvec);
    Oracle out;
    for (int z = 0; z < nz; ++z)
    {
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
            {
                const auto [rho, grad] = fourier_sum(
                    ws, {static_cast<double>(x) / nx, static_cast<double>(y) / ny, static_cast<double>(z) / nz}, gga);
                double sigma[3]{};
                for (int d = 0; d < 3; ++d)
                {
                    sigma[0] += grad[0][d] * grad[0][d];
                    sigma[1] += grad[0][d] * grad[1][d];
                    sigma[2] += grad[1][d] * grad[1][d];
                }
                out.min_cross = std::min(out.min_cross, sigma[1]);
                const double ra = std::max(rho[0], 0.);
                const double rb = std::max(rho[1], 0.);
                if (ra + rb < 1e-12)
                    continue;
                const auto point = cpu::xc::evaluate_xc(xc, ra, rb, sigma[0], sigma[1], sigma[2]);
                out.energy += point.energy_density;
                if (xc == cpu::xc::XCType::LSDA || xc == cpu::xc::XCType::PZ81)
                    out.energy += (rho[0] - ra) * point.vrho_alpha + (rho[1] - rb) * point.vrho_beta;
                if (rho[1] < 0)
                {
                    ++out.clipped_points;
                    double norm = 0;
                    for (int d = 0; d < 3; ++d)
                    {
                        const double f = 2 * point.vsigma_bb * grad[1][d] + point.vsigma_ab * grad[0][d];
                        norm += f * f;
                    }
                    out.max_clipped_flux = std::max(out.max_clipped_flux, std::sqrt(norm));
                }
            }
        }
    }
    out.energy *= ws.omega / (nx * ny * nz);
    return out;
}
struct FrozenDensity
{
    AccReal omega;
    std::vector<Vec3> metric;
    xt::xarray<Complex> rho;
    std::vector<xt::xarray<Complex>> spins;
    explicit FrozenDensity(const PWWorkspace& ws)
        : omega(ws.omega), metric(ws.gvec->g), rho(ws.rho_G), spins(ws.rho_spin_G)
    {
    }
    void apply(PWWorkspace& ws, GVectorList& modes, int lane, double h) const
    {
        Mat3 f;
        for (int k = 0; k < 3; ++k)
            f(k, k) = 1;
        f(kVoigtRow[lane], kVoigtCol[lane]) += h;
        if (kVoigtRow[lane] != kVoigtCol[lane])
            f(kVoigtCol[lane], kVoigtRow[lane]) += h;
        const double j = f.det();
        ws.omega = omega * j;
        const auto inverse = f.inverse().transpose();
        for (std::size_t g = 0; g < metric.size(); ++g)
            modes.g[g] = inverse * metric[g];
        ws.rho_G = rho / j;
        if (ws.nspin == 2)
        {
            for (int s = 0; s < 2; ++s)
                ws.rho_spin_G[s] = spins[s] / j;
        }
    }
};
// All six strain derivatives of the existing discrete energy.
void expect_virial_matches_affine_derivatives(cpu::xc::XCType xc, int spin, bool clipped, const char* name,
                                              bool empty_beta = false)
{
    GVectorList modes;
    PWWorkspace ws;
    configure_triclinic(ws, modes, spin, clipped);
    if (empty_beta)
    {
        ws.rho_spin_G[1].fill(Complex{});
        ws.rho_G = ws.rho_spin_G[0];
    }
    XCBuilder builder;
    builder.prepare(ws);
    evaluate_step(ws, builder, xc);
    const auto virial = builder.virial_ha();
    const auto baseline = direct_quadrature(ws, xc);
    EXPECT_NEAR(ws.E_xc, baseline.energy, 2e-11);
    if (cpu::xc::is_gga(xc) && spin == 2)
    {
        if (!empty_beta)
        {
            EXPECT_LT(baseline.min_cross, -1e-5);
        }
        for (int k = 3; k < 6; ++k)
            EXPECT_GT(std::abs(virial[k]), 1e-6);
    }
    if (clipped)
    {
        EXPECT_GT(baseline.clipped_points, 0);
        if (cpu::xc::is_gga(xc))
        {
            EXPECT_GT(baseline.max_clipped_flux, 1e-8);
        }
    }
    const FrozenDensity reference(ws);
    double largest = 0;
    for (double h : {1e-3, 3e-4, 1e-4})
    {
        for (int lane = 0; lane < 6; ++lane)
        {
            double energies[4];
            const double offsets[4] = {h, -h, 2 * h, -2 * h};
            for (int s = 0; s < 4; ++s)
            {
                reference.apply(ws, modes, lane, offsets[s]);
                evaluate_step(ws, builder, xc);
                energies[s] = ws.E_xc;
            }
            const double fac = lane < 3 ? 1 : 2;
            const double fd = -(8 * (energies[0] - energies[1]) - (energies[2] - energies[3])) / (12 * h * fac);
            largest = std::max(largest, std::abs(fd - virial[lane]));
            EXPECT_NEAR(fd, virial[lane], 1e-8) << "h=" << h << " lane=" << lane;
        }
    }
    reference.apply(ws, modes, 0, 0);
    evaluate_step(ws, builder, xc);
    for (int k = 0; k < 6; ++k)
        EXPECT_DOUBLE_EQ(builder.virial_ha()[k], virial[k]);
    std::printf("XC_VIRIAL %s max_five_point_error_Ha=%.12g\n", name, largest);
}
} // namespace

TEST(XCBuilder, StepAddsCoreToXcInputOnly)
{
    // E_xc[ρ_v + ρ_c] equals E_xc of the summed density; ρ_v is unchanged.
    PWWorkspace ws;
    GVectorList modes;
    configure(ws, modes, 1);
    XCBuilder builder;
    builder.prepare(ws);
    const xt::xarray<Complex> core = .5 * ws.rho_G;
    const xt::xarray<Complex> valence = ws.rho_G;
    ws.core_G = {core.data(), core.size()};
    builder.step(ws, cpu::xc::XCType::PBE);
    const auto augmented = ws.E_xc;
    const xt::xarray<Complex> potential = ws.V_xc_G;
    EXPECT_EQ(ws.rho_G, valence);
    ws.core_G = {};
    ws.rho_G = valence + core;
    builder.step(ws, cpu::xc::XCType::PBE);
    EXPECT_NEAR(ws.E_xc, augmented, 1e-14);
    for (int ig = 0; ig < ws.n_g; ++ig)
        EXPECT_NEAR(std::abs(ws.V_xc_G[ig] - potential[ig]), 0, 1e-14);
}

TEST(XCBuilder, StepSpinSplitsCoreAndKeepsValenceDoubleCounting)
{
    PWWorkspace ws;
    GVectorList modes;
    configure(ws, modes, 2);
    XCBuilder builder;
    builder.prepare(ws);
    const auto valence = ws.rho_spin_G;
    const xt::xarray<Complex> core = .5 * ws.rho_G;
    ws.core_G = {core.data(), core.size()};
    builder.step_spin(ws, cpu::xc::XCType::PBE);
    const auto augmented = ws.E_xc;
    AccReal contraction = 0;
    for (int spin = 0; spin < 2; ++spin)
    {
        EXPECT_EQ(ws.rho_spin_G[spin], valence[spin]);
        for (int ig = 0; ig < ws.n_g; ++ig)
            contraction += ws.omega * std::real(std::conj(valence[spin][ig]) * ws.V_xc_spin_G[spin][ig]);
    }
    EXPECT_NEAR(ws.e_xc_int_spin, contraction, 1e-14);
    ws.core_G = {};
    for (int spin = 0; spin < 2; ++spin)
        ws.rho_spin_G[spin] = valence[spin] + .5 * core;
    builder.step_spin(ws, cpu::xc::XCType::PBE);
    EXPECT_NEAR(ws.E_xc, augmented, 1e-14);
}

TEST(XCBuilder, StepMatchesSinglePointValueForUniformDensity)
{
    for (auto type : kFunctionals)
    {
        SCOPED_TRACE(static_cast<int>(type));
        GVectorList modes;
        PWWorkspace ws;
        configure(ws, modes, 1);
        ws.rho_G.fill(Complex(0));
        ws.rho_G[0] = .04;
        XCBuilder builder;
        builder.prepare(ws);
        builder.step(ws, type);
        const auto reference = cpu::xc::evaluate_xc(type, .02, .02);
        EXPECT_NEAR(ws.E_xc, ws.omega * reference.energy_density, 2e-11);
        for (double value : ws.V_xc_r)
            EXPECT_NEAR(value, reference.vrho_alpha, 2e-12);
        EXPECT_NEAR(ws.V_xc_G[0].real(), reference.vrho_alpha, 2e-12);
        for (int g = 1; g < ws.n_g; ++g)
            EXPECT_LT(std::abs(ws.V_xc_G[g]), 2e-12);
        expect_uniform_single_point(type, false);
    }
}

TEST(XCBuilder, StepScreensWeakTotalGradientsForRoundedRestrictedPbe)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    modes.explicit_fft_grid = true;
    ws.rho_G = xt::xarray<Complex>{1e-5, 1.75e-6, 1.75e-6, 0., 0.};
    XCBuilder builder(true);
    builder.prepare(ws);
    builder.step(ws, cpu::xc::XCType::PBE);

    // rho(x) = 1e-5 + 3.5e-6 cos(pi x), x_j = 6j/8 Bohr. Only j=2,6
    // have |grad rho|² > 1e-10. Sum (336/8) rho_j eps_xc over j=0..7
    // with PBE (1996), Eqs. 7, 8, 14 and original PW92, setting s=t=0
    // at the other six points. Dropping all gradients gives -8.40108e-5 Ha.
    EXPECT_NEAR(ws.E_xc, -8.68365499580469e-5, 1e-12);
}

TEST(XCBuilder, StepSpinMatchesSinglePointValueForUniformDensity)
{
    for (auto type : kFunctionals)
    {
        SCOPED_TRACE(static_cast<int>(type));
        expect_uniform_single_point(type, true);
    }
}

TEST(XCBuilder, StepUsesSmallerPbeGridOnlyForRequestedPredictor)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto pbe = cpu::xc::XCType::PBE;
    const double coarse = quadrature_energy(ws, pbe, true);
    const double full = quadrature_energy(ws, pbe);
    ASSERT_GT(std::abs(coarse - full), 1e-9);
    builder.step(ws, pbe, XCBuilder::Quadrature::predictor);
    EXPECT_NEAR(ws.E_xc, coarse, 2e-11);
    expect_energy_adjoint(ws, builder, pbe);
}

TEST(XCBuilder, StepMatchesQuadratureEnergyAndAdjointNearNyquist)
{
    for (auto type : kFunctionals)
    {
        SCOPED_TRACE(static_cast<int>(type));
        GVectorList modes;
        PWWorkspace ws;
        configure(ws, modes, 1);
        XCBuilder builder;
        builder.prepare(ws);
        expect_energy_adjoint(ws, builder, type);
    }
}

TEST(XCBuilder, StepSpinMatchesQuadratureEnergyAndSpinWeightedAdjoint)
{
    for (auto type : kFunctionals)
    {
        SCOPED_TRACE(static_cast<int>(type));
        GVectorList modes;
        PWWorkspace ws;
        configure(ws, modes, 2);
        XCBuilder builder;
        builder.prepare(ws);
        expect_energy_adjoint(ws, builder, type);
    }
}

TEST(XCBuilder, StepSpinTranslatesPotentialAndPreservesVirial)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    ws.rho_spin_G[1][1] = Complex(-.0006, .0011);
    ws.rho_spin_G[1][2] = std::conj(ws.rho_spin_G[1][1]);
    ws.fft_nx = ws.fft_ny = ws.fft_nz = 12;
    ws.nr = 12 * 12 * 12;
    ws.nc = 7 * 12 * 12;
    ws.fft = std::make_unique<FFTPlan3D>(12, 12, 12);
    XCBuilder builder;
    builder.prepare(ws);
    builder.step_spin(ws, cpu::xc::XCType::PBEsol);
    const auto virial = builder.virial_ha();
    auto expected = ws.V_xc_spin_G;
    for (int spin = 0; spin < 2; ++spin)
    {
        for (int mode = 0; mode < ws.n_g; ++mode)
        {
            const int shift = modes.h[mode] + modes.k[mode];
            const auto phase = std::polar(1.0, 2 * M_PI * shift / 12);
            ws.rho_spin_G[spin][mode] *= phase;
            expected[spin][mode] *= phase;
        }
    }
    builder.step_spin(ws, cpu::xc::XCType::PBEsol);
    for (int spin = 0; spin < 2; ++spin)
    {
        for (int mode = 0; mode < ws.n_g; ++mode)
            EXPECT_LT(std::abs(ws.V_xc_spin_G[spin][mode] - expected[spin][mode]), 1e-12);
    }
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_NEAR(builder.virial_ha()[lane], virial[lane], 1e-11);
}

TEST(XCBuilder, StepSpinUsesCurrentMetricAndModeOrderAtSameShape)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    XCBuilder builder;
    builder.prepare(ws);
    expect_energy_adjoint(ws, builder);
    configure(ws, modes, 2, 1.37);
    modes.h[1] = 2;
    modes.h[2] = -2;
    modes.g[1][0] *= 2.0 / 3;
    modes.g[2][0] *= 2.0 / 3;
    // Change list order, including G=0, at the same FFT shape.
    for (int g = 0; g < 2; ++g)
    {
        const int other = 4 - g;
        std::swap(modes.h[g], modes.h[other]);
        std::swap(modes.k[g], modes.k[other]);
        std::swap(modes.l[g], modes.l[other]);
        std::swap(modes.g[g], modes.g[other]);
        std::swap(ws.rho_G[g], ws.rho_G[other]);
        for (int spin = 0; spin < 2; ++spin)
            std::swap(ws.rho_spin_G[spin][g], ws.rho_spin_G[spin][other]);
    }
    // The cached plan depends only on shape; mapping and metric must be
    // consumed from this new cell/list even without another allocation.
    expect_energy_adjoint(ws, builder);
}

TEST(XCBuilder, StepRejectsMolecularFunctionals)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    XCBuilder builder;
    builder.prepare(ws);
    EXPECT_THROW(builder.step(ws, cpu::xc::XCType::PW92), std::invalid_argument);
    EXPECT_THROW(builder.step(ws, cpu::xc::XCType::M062X), std::invalid_argument);
    EXPECT_THROW(builder.step(ws, cpu::xc::XCType::WB97M), std::invalid_argument);
    EXPECT_THROW(builder.step(ws, cpu::xc::XCType::WB97X), std::invalid_argument);
}

TEST(XCBuilder, StepRejectsAliasedNyquistModes)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    XCBuilder builder;
    builder.prepare(ws);
    modes.h[1] = 4;
    modes.h[2] = -4;
    EXPECT_THROW(builder.step(ws, cpu::xc::XCType::PBE), std::invalid_argument);
}

TEST(XCBuilder, StepSpinContinuesLocalFunctionalsThroughEitherEmptyChannel)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    XCBuilder builder;
    builder.prepare(ws);
    for (auto type : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PZ81})
    {
        for (int spin : {0, 1})
        {
            const auto sample = [&](double majority, double minority) {
                ws.rho_spin_G[spin].fill(Complex(0));
                ws.rho_spin_G[1 - spin].fill(Complex(0));
                ws.rho_spin_G[spin][0] = majority;
                ws.rho_spin_G[1 - spin][0] = minority;
                ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
                builder.step_spin(ws, type);
                return ws.E_xc / ws.omega;
            };
            EXPECT_EQ(sample(-.01, -.02), 0);
            EXPECT_EQ(sample(0, 0), 0);
            for (double majority : {1e-8, 1e-4, .05, .5})
            {
                const auto edge = cpu::xc::evaluate_xc(type, majority, 0);
                for (double fraction : {-.1, -1e-10, 0., 1e-10, .3})
                {
                    const double minority = majority * fraction;
                    const auto ref = fraction > 0 ? cpu::xc::evaluate_xc(type, majority, minority) : edge;
                    EXPECT_NEAR(sample(majority, minority),
                                ref.energy_density + std::min(minority, 0.) * edge.vrho_beta, 1e-13 * majority);
                    EXPECT_NEAR(ws.V_xc_spin_G[1 - spin][0].real(), ref.vrho_beta, 1e-12);
                    const double potential = ws.V_xc_spin_G[spin][0].real();
                    if (fraction >= 0)
                    {
                        EXPECT_NEAR(potential, ref.vrho_alpha, 1e-12);
                    }
                    else
                    {
                        const double step = majority * 1e-5;
                        const double plus = sample(majority + step, minority);
                        const double minus = sample(majority - step, minority);
                        EXPECT_NEAR(potential, (plus - minus) / (2 * step), 2e-8);
                    }
                }
            }
        }
    }
}

TEST(XCBuilder, StepSpinUsesSignedTotalAndClippedPolarizationForLsdaMp1)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto type = cpu::xc::XCType::LSDA;
    auto h = std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1");
    cpu::pw::PW method{{h}, 6, type};
    method.set_spin(true);
    method.set_smearing(electronic::Smearing::methfessel_paxton);
    builder.configure_spin(method);
    for (int spin : {0, 1})
    {
        const auto sample = [&](double a, double b) {
            ws.rho_spin_G[spin].fill(Complex(0));
            ws.rho_spin_G[1 - spin].fill(Complex(0));
            ws.rho_spin_G[spin][0] = a;
            ws.rho_spin_G[1 - spin][0] = b;
            ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
            builder.step_spin(ws, type);
        };
        for (auto [a, b, up, down] : {std::array{.05, -.01, .04, 0.}, std::array{.04, 0., .04, 0.},
                                      std::array{.01, -.05, .04, 0.}, std::array{-.01, -.03, .03, .01}})
        {
            sample(a, b);
            const auto ref = cpu::xc::evaluate_xc(type, up, down);
            const double energy = a + b < 0 ? -ref.energy_density : ref.energy_density;
            const double contraction = a * ref.vrho_alpha + b * ref.vrho_beta;
            EXPECT_NEAR(ws.E_xc / ws.omega, energy, 1e-13);
            EXPECT_NEAR(ws.V_xc_spin_G[spin][0].real(), ref.vrho_alpha, 1e-12);
            EXPECT_NEAR(ws.V_xc_spin_G[1 - spin][0].real(), ref.vrho_beta, 1e-12);
            EXPECT_NEAR(ws.e_xc_int_spin / ws.omega, contraction, 1e-13);
            EXPECT_NEAR(builder.virial_ha()[0] / ws.omega, contraction - energy, 1e-13);
        }
        sample(.05, -.05 + 1e-11);
        EXPECT_EQ(ws.E_xc, 0);
        EXPECT_EQ(ws.e_xc_int_spin, 0);
    }
    method.set_smearing(electronic::Smearing::methfessel_paxton, 0.02, 2);
    builder.configure_spin(method);
    builder.step_spin(ws, type);
    EXPECT_NE(ws.E_xc, 0);
}

TEST(XCBuilder, StepSpinContractsSignedMp1GgaWithOriginalValence)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    XCBuilder builder;
    builder.prepare(ws);
    ws.rho_spin_G[0].fill(Complex(0));
    ws.rho_spin_G[1].fill(Complex(0));
    ws.rho_spin_G[0][0] = .05;
    ws.rho_spin_G[1][0] = -.01;
    ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
    auto h = std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1");
    for (auto type : kFunctionals)
    {
        if (!cpu::xc::is_pbe_family(type))
            continue;
        cpu::pw::PW method{{h}, 6, type};
        method.set_spin(true);
        method.set_smearing(electronic::Smearing::methfessel_paxton);
        builder.configure_spin(method);
        builder.step_spin(ws, type);
        // Uniform field, QE 7.6 local row.
        constexpr double energy = -.013726600509598378;
        constexpr double integral = -.05 * .45276250200344215 + .01 * .19279332738966373;
        EXPECT_NEAR(ws.E_xc / ws.omega, energy, 1e-13);
        EXPECT_NEAR(ws.e_xc_int_spin / ws.omega, integral, 1e-13);
        EXPECT_NEAR(builder.virial_ha()[0] / ws.omega, integral - energy, 1e-13);
        if (type == cpu::xc::XCType::PBE)
        {
            builder.step_spin(ws, type, electronic::PbeEndpoint::LowDensity);
            EXPECT_EQ(ws.V_xc_spin_G[1][0].real(), 0);
        }
        method.set_smearing(electronic::Smearing::methfessel_paxton, 0.02, 2);
        builder.configure_spin(method);
        builder.step_spin(ws, type);
        EXPECT_EQ(ws.V_xc_spin_G[1][0].real(), 0);
        method.set_smearing(electronic::Smearing::gaussian);
        XCBuilder qe(true);
        qe.prepare(ws);
        qe.configure_spin(method);
        qe.step_spin(ws, type);
        EXPECT_NEAR(ws.V_xc_spin_G[1][0].real(), -.19279332738966373, 1e-13);
        method.set_smearing(electronic::Smearing::none);
        qe.configure_spin(method);
        qe.step_spin(ws, type);
        EXPECT_NEAR(ws.E_xc / ws.omega, energy, 1e-13);
        EXPECT_NEAR(ws.e_xc_int_spin / ws.omega, integral, 1e-13);
        EXPECT_NEAR(ws.V_xc_spin_G[1][0].real(), -.19279332738966373, 1e-13);
    }
}

TEST(XCBuilder, StepSpinKeepsEnergyVariationAndDoubleCountingForSignedFields)
{
    for (auto type : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PBE, cpu::xc::XCType::PBEsol, cpu::xc::XCType::RevPBE,
                      cpu::xc::XCType::RPBE})
    {
        GVectorList modes;
        PWWorkspace ws;
        configure(ws, modes, 2);
        // The alpha Fourier field is negative at some quadrature points,
        // away from clipping boundaries. Beta keeps the total density finite.
        ws.rho_spin_G[0].fill(Complex(0));
        ws.rho_spin_G[0][0] = .001;
        ws.rho_spin_G[0][1] = Complex(.002, .0007);
        ws.rho_spin_G[0][2] = std::conj(ws.rho_spin_G[0][1]);
        ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
        XCBuilder builder;
        builder.prepare(ws);
        expect_energy_adjoint(ws, builder, type);
    }
}

TEST(XCBuilder, StepSpinMasksOnlyLocalPbePotentialForInactiveSpin)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    for (auto& spin : ws.rho_spin_G)
        spin.fill(Complex(0));
    ws.rho_spin_G[0][0] = .2;
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto pbe = cpu::xc::XCType::PBE;
    for (double offset : {0., -.01})
    {
        // beta = offset + amplitude cos(pi x), always nonpositive.
        const double amplitude = offset == 0 ? 0 : .004;
        ws.rho_spin_G[1][0] = offset;
        ws.rho_spin_G[1][1] = ws.rho_spin_G[1][2] = amplitude / 2;
        ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
        builder.step_spin(ws, pbe);
        // Unit constant direction selects the local mean. The cosine
        // direction tests the flux through <q_beta, D cos(pi x)>.
        EXPECT_NEAR(ws.V_xc_spin_G[1][0].real(), 0., 1e-12);
        double work = 0;
        for (int i = 0; i < 8; ++i)
        {
            const double d = -M_PI * std::sin(i * M_PI / 4);
            const double g = amplitude * d;
            const auto point = cpu::xc::evaluate_xc(pbe, .2, 0., 0., 0., g * g);
            work += 2 * point.vsigma_bb * g * d / 8;
        }
        EXPECT_NEAR(ws.V_xc_spin_G[1][1].real(), work, 1e-12);
        EXPECT_NEAR(ws.V_xc_spin_G[1][1].imag(), 0., 1e-12);
    }
}

TEST(XCBuilder, StepVirialMatchesAffineDerivativeOfEnergy)
{
    static const char* names[] = {"RKS_LSDA", "RKS_PBE",     "RKS_PBEsol", "RKS_revPBE",
                                  "RKS_RPBE", "RKS_PW86PBE", "RKS_PZ81",   "RKS_SlaterPW92"};
    for (std::size_t x = 0; x < std::size(kFunctionals); ++x)
    {
        SCOPED_TRACE(names[x]);
        expect_virial_matches_affine_derivatives(kFunctionals[x], 1, false, names[x]);
    }
}

TEST(XCBuilder, StepSpinVirialMatchesAffineDerivativeOfEnergy)
{
    static const char* names[2][std::size(kFunctionals)] = {
        {"UKS_LSDA", "UKS_PBE", "UKS_PBEsol", "UKS_revPBE", "UKS_RPBE", "UKS_PW86PBE", "UKS_PZ81", "UKS_SlaterPW92"},
        {"Clipped_LSDA", "Clipped_PBE", "Clipped_PBEsol", "Clipped_revPBE", "Clipped_RPBE", "Clipped_PW86PBE",
         "Clipped_PZ81", "Clipped_SlaterPW92"}};
    for (int clipped = 0; clipped < 2; ++clipped)
    {
        for (std::size_t x = 0; x < std::size(kFunctionals); ++x)
        {
            SCOPED_TRACE(names[clipped][x]);
            expect_virial_matches_affine_derivatives(kFunctionals[x], 2, clipped == 1, names[clipped][x]);
        }
    }
}

TEST(XCBuilder, StepSpinVirialFollowsConstantZeroBetaTangent)
{
    for (auto model : kFunctionals)
        expect_virial_matches_affine_derivatives(model, 2, false, "EmptyBeta", true);
}
TEST(XCBuilder, StepVirialEqualsUniformDensityPressure)
{
    for (auto xc : kFunctionals)
    {
        SCOPED_TRACE(static_cast<int>(xc));
        GVectorList modes_r;
        PWWorkspace r;
        configure_triclinic(r, modes_r, 1, false, true);
        XCBuilder br;
        br.prepare(r);
        evaluate_step(r, br, xc);
        const auto point = cpu::xc::evaluate_xc(xc, .035, .035);
        const double pressure = r.omega * (.035 * point.vrho_alpha + .035 * point.vrho_beta - point.energy_density);
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(br.virial_ha()[k], k < 3 ? pressure : 0, 2e-11);
    }
}

TEST(XCBuilder, StepSpinMatchesStepForUnpolarizedUniformDensity)
{
    for (auto xc : kFunctionals)
    {
        SCOPED_TRACE(static_cast<int>(xc));
        GVectorList modes_r;
        GVectorList modes_s;
        PWWorkspace r;
        PWWorkspace s;
        configure_triclinic(r, modes_r, 1, false, true);
        configure_triclinic(s, modes_s, 2, false, true);
        s.rho_spin_G[0] = .5 * r.rho_G;
        s.rho_spin_G[1] = .5 * r.rho_G;
        s.rho_G = r.rho_G;
        XCBuilder br;
        XCBuilder bs;
        br.prepare(r);
        bs.prepare(s);
        evaluate_step(r, br, xc);
        evaluate_step(s, bs, xc);
        EXPECT_NEAR(r.E_xc, s.E_xc, 2e-12);
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(br.virial_ha()[k], bs.virial_ha()[k], 2e-12);
    }
}

TEST(XCBuilder, StepSpinIntegratesUnequalUniformDensitiesAcrossPartialBlocks)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 2);
    ws.fft_nx = 14;
    ws.fft_ny = 12;
    ws.fft_nz = 10;
    ws.fft = std::make_unique<FFTPlan3D>(14, 12, 10);
    ws.nr = ws.fft->nr();
    ws.nc = ws.fft->nc();
    ws.rho_spin_G[0].fill(Complex{});
    ws.rho_spin_G[1].fill(Complex{});
    ws.rho_spin_G[0][0] = .03;
    ws.rho_spin_G[1][0] = .01;
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto xc = cpu::xc::XCType::PBEsol;
    builder.step_spin(ws, xc);
    const auto point = cpu::xc::evaluate_xc(xc, .03, .01);
    const double virial = ws.omega * (.03 * point.vrho_alpha + .01 * point.vrho_beta - point.energy_density);
    EXPECT_NEAR(ws.E_xc, ws.omega * point.energy_density, 2e-11);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_NEAR(builder.virial_ha()[lane], lane < 3 ? virial : 0, 2e-11);
}

TEST(XCBuilder, StepSpinPreservesCompletedVirialOnRejectedOrIncompleteInput)
{
    GVectorList modes;
    PWWorkspace ws;
    configure_triclinic(ws, modes, 2, false);
    XCBuilder builder;
    builder.prepare(ws);
    evaluate_step(ws, builder, cpu::xc::XCType::PBE);
    const auto before = builder.virial_ha();
    const auto channel = ws.rho_spin_G[1];
    ws.rho_spin_G[1] = xt::zeros<Complex>({1});
    EXPECT_THROW(builder.step_spin(ws, cpu::xc::XCType::PBE), std::invalid_argument);
    EXPECT_EQ(builder.virial_ha(), before);
    ws.rho_spin_G[1] = channel;
    ws.fft.reset();
    builder.step_spin(ws, cpu::xc::XCType::PBE);
    EXPECT_EQ(builder.virial_ha(), before);
}

TEST(XCBuilder, ResponseMatchesFiniteDifferenceForRestrictedAndUnequalSpins)
{
    for (int spin : {1, 2})
    {
        for (auto type : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PBE, cpu::xc::XCType::PBEsol, cpu::xc::XCType::RevPBE,
                          cpu::xc::XCType::RPBE, cpu::xc::XCType::SlaterPW92})
        {
            GVectorList modes;
            PWWorkspace ws;
            configure(ws, modes, spin);
            XCBuilder response;
            response.prepare(ws);
            expect_fused_response(ws, response, type);
            // Same grid shape, changed density and Cartesian metric: a cached
            // reference must follow the physical input rather than its address.
            ws.rho_G *= 1.03;
            for (auto& rho : ws.rho_spin_G)
                rho *= 1.03;
            for (auto& g : modes.g)
            {
                for (int d = 0; d < 3; ++d)
                    g[d] *= 1.1;
            }
            expect_fused_response(ws, response, type);
        }
    }
}

TEST(XCBuilder, ResponseMatchesFiniteDifferenceAcrossClippingAndLowDensityCutoffs)
{
    for (auto type : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PBE, cpu::xc::XCType::PBEsol, cpu::xc::XCType::RevPBE,
                      cpu::xc::XCType::RPBE, cpu::xc::XCType::SlaterPW92})
    {
        GVectorList modes;
        PWWorkspace ws;
        configure(ws, modes, 2);
        ws.rho_spin_G[0].fill(Complex(0));
        ws.rho_spin_G[0][0] = .001;
        ws.rho_spin_G[0][1] = Complex(.002, .0007);
        ws.rho_spin_G[0][2] = std::conj(ws.rho_spin_G[0][1]);
        ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
        XCBuilder response;
        response.prepare(ws);
        expect_fused_response(ws, response, type);
        for (auto& rho : ws.rho_spin_G)
            rho.fill(Complex(0));
        ws.rho_spin_G[0][0] = 4.2e-13;
        ws.rho_spin_G[1][0] = 6.5e-13;
        ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
        expect_fused_response(ws, response, type, true);
    }
}

TEST(XCBuilder, ResponseRejectsInvalidCallBeforeChangingOutput)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    XCBuilder response;
    response.prepare(ws);
    std::vector<AccReal> output(ws.nr, 7);
    const XCBuilder::ResponseChannel channels[] = {
        {{ws.rho_G.data(), ws.rho_G.size()}, {ws.rho_G.data(), ws.rho_G.size()}, output}};
    EXPECT_THROW(response.response(ws, cpu::xc::XCType::PBE, channels, 0), std::invalid_argument);
    EXPECT_THROW(response.response(ws, cpu::xc::XCType::PW92, channels, 1e-4), std::invalid_argument);
    for (const auto value : output)
        EXPECT_EQ(value, 7);
}

TEST(XCBuilder, ResponsePreservesLastCompletedVirial)
{
    GVectorList modes;
    PWWorkspace ws;
    configure_triclinic(ws, modes, 2, false);
    XCBuilder builder;
    builder.prepare(ws);
    evaluate_step(ws, builder, cpu::xc::XCType::PBE);
    const auto before = builder.virial_ha();
    std::vector<Complex> variation(ws.n_g, Complex{});
    std::array<std::vector<AccReal>, 2> output;
    for (auto& v : output)
        v.resize(ws.nr);
    std::array<XCBuilder::ResponseChannel, 2> channels;
    for (int s = 0; s < 2; ++s)
        channels[s] = {{ws.rho_spin_G[s].data(), static_cast<std::size_t>(ws.n_g)}, variation, output[s]};
    builder.response(ws, cpu::xc::XCType::PBE, channels, 1e-4);
    EXPECT_EQ(builder.virial_ha(), before);
}

TEST(XcPredictor, StepRunsFullQuadratureWhenDisabled)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto pbe = cpu::xc::XCType::PBE;
    XcPredictor disabled(false, 20);
    EXPECT_FALSE(disabled.active());
    disabled.step(builder, ws, pbe);
    EXPECT_NEAR(ws.E_xc, quadrature_energy(ws, pbe), 2e-11);
    // A single-iteration budget leaves no non-accepting sweep.
    EXPECT_FALSE(XcPredictor(true, 1).active());
}

TEST(XcPredictor, StepAfterAnchorReproducesFullQuadratureAtAnchorDensity)
{
    GVectorList modes;
    PWWorkspace ws;
    configure(ws, modes, 1);
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto pbe = cpu::xc::XCType::PBE;
    const double coarse = quadrature_energy(ws, pbe, true);
    const double full = quadrature_energy(ws, pbe);
    ASSERT_GT(std::abs(coarse - full), 1e-9);
    XcPredictor predictor(true, 20);
    predictor.step(builder, ws, pbe);
    EXPECT_NEAR(ws.E_xc, coarse, 2e-11);
    predictor.advance(0, XcPredictor::kAnchorResidual, false);
    ASSERT_TRUE(predictor.active());
    predictor.step(builder, ws, pbe); // anchoring step: full result
    EXPECT_NEAR(ws.E_xc, full, 2e-11);
    const auto anchored = ws.V_xc_G;
    predictor.step(builder, ws, pbe); // corrected predictor, same density
    EXPECT_NEAR(ws.E_xc, full, 2e-11);
    for (int i = 0; i < ws.n_g; ++i)
        EXPECT_LT(std::abs(ws.V_xc_G[i] - anchored[i]), 1e-13) << i;
}

TEST(XcPredictor, AdvanceStopsAtFinalBandsOrHalfBudget)
{
    XcPredictor bands(true, 20);
    bands.advance(0, 1, true);
    EXPECT_FALSE(bands.active());
    XcPredictor budget(true, 20);
    budget.advance(8, 1, false);
    EXPECT_TRUE(budget.active());
    budget.advance(9, 1, false); // iteration 10 of 20 starts the reserve
    EXPECT_FALSE(budget.active());
}

TEST(XCBuilder, StepSpinProjectsBeforeLibxc722Screening)
{
    PWWorkspace ws;
    GVectorList modes;
    configure(ws, modes, 2);
    for (auto& channel : ws.rho_spin_G)
        channel.fill(Complex{});
    ws.rho_spin_G[0][0] = 1e-13;
    ws.rho_spin_G[1][0] = -.01;
    ws.rho_G = ws.rho_spin_G[0] + ws.rho_spin_G[1];
    XCBuilder builder;
    builder.prepare(ws);
    constexpr auto analytic = ATV::electronic::PbeEndpoint::LowDensity;
    builder.step_spin(ws, cpu::xc::XCType::PBE, analytic);
    EXPECT_LT(ws.E_xc, 0);
    EXPECT_LT(ws.V_xc_spin_G[0][0].real(), 0);
    EXPECT_EQ(ws.V_xc_spin_G[1][0].real(), 0);
    EXPECT_THROW(builder.step_spin(ws, cpu::xc::XCType::LSDA, analytic), std::invalid_argument);
}
