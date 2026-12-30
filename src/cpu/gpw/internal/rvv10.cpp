/// @file cpu/gpw/internal/rvv10.cpp
/// @brief RPS evaluation of rVV10 nonlocal correlation.
///
/// Energy + self-consistent potential of the nonlocal correlation on the grid.

#include "atomiverse/cpu/gpw/internal/rvv10.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/gpw/internal/grid_fft.h"
#include "atomiverse/cpu/gpw/internal/nonlocal_convolution.h"
#include "atomiverse/cpu/gpw/internal/rvv10_kernel_data.h"
#include "atomiverse/cpu/gpw/internal/stage_timer.h"

namespace ATV::cpu::gpw
{
namespace
{

constexpr double kPi = std::numbers::pi;
constexpr double kRhoCut = 1e-10;

/// @brief Second derivatives of the natural cubic splines through the unit
///        vectors on the mesh @p x, n × n by rows.
void init_p_spline_d2(const double* x, int n, std::vector<double>& d2)
{
    d2.assign(static_cast<std::size_t>(n) * n, 0.0);
    std::vector<double> y(n);
    std::vector<double> temp(n);
    for (int P_i = 0; P_i < n; ++P_i)
    {
        double* row = d2.data() + static_cast<std::ptrdiff_t>(P_i) * n;
        std::ranges::fill(y, 0.0);
        y[P_i] = 1.0;
        temp[0] = 0.0;
        for (int i = 1; i < n - 1; ++i)
        {
            const double temp1 = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1]);
            const double temp2 = temp1 * row[i - 1] + 2.0;
            row[i] = (temp1 - 1.0) / temp2;
            temp[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
            temp[i] = (6.0 * temp[i] / (x[i + 1] - x[i - 1]) - temp1 * temp[i - 1]) / temp2;
        }
        for (int i = n - 2; i >= 0; --i)
            row[i] = row[i] * row[i + 1] + temp[i];
    }
}

/// @brief Evaluate all p_α(q) and dp_α/dq via cubic spline on Kronecker basis.
void palpha_and_deriv_at_q(const double* x, const std::vector<double>& d2, int n, double q, double* p_out,
                           double* dp_out)
{
    int lower = 0;
    int upper = n - 1;
    if (q <= x[0])
    {
        for (int a = 0; a < n; ++a)
        {
            p_out[a] = (a == 0) ? 1.0 : 0.0;
            if (dp_out)
                dp_out[a] = 0.0;
        }
        return;
    }
    if (q >= x[n - 1])
    {
        for (int a = 0; a < n; ++a)
        {
            p_out[a] = (a == n - 1) ? 1.0 : 0.0;
            if (dp_out)
                dp_out[a] = 0.0;
        }
        return;
    }
    while (upper - lower > 1)
    {
        const int mid = (upper + lower) / 2;
        if (q > x[mid])
        {
            lower = mid;
        }
        else
        {
            upper = mid;
        }
    }
    const double dx = x[upper] - x[lower];
    const double const_ = dx * dx / 6.0;
    const double a = (x[upper] - q) / dx;
    const double b = (q - x[lower]) / dx;
    const double c = (a * a * a - a) * const_;
    const double d = (b * b * b - b) * const_;
    // da/dq = -1/dx, db/dq = 1/dx
    // dc/dq = (3a²-1) * da/dq * const_ ; same for d with b
    const double e = (3.0 * a * a - 1.0) * (dx / 6.0);
    const double f = (3.0 * b * b - 1.0) * (dx / 6.0);
    for (int P_i = 0; P_i < n; ++P_i)
    {
        const double yl = (P_i == lower) ? 1.0 : 0.0;
        const double yu = (P_i == upper) ? 1.0 : 0.0;
        const double* row = d2.data() + static_cast<std::ptrdiff_t>(P_i) * n;
        const double d2l = row[lower];
        const double d2u = row[upper];
        p_out[P_i] = a * yl + b * yu + c * d2l + d * d2u;
        if (dp_out)
        {
            // dP_dq0 = (y_hi - y_low)/dq - e*d2_low + f*d2_hi
            dp_out[P_i] = (yu - yl) / dx - e * d2l + f * d2u;
        }
    }
}

/// Local wave vector q0 at one point, with its derivatives.
struct LocalQ
{
    double q0 = kRvv10QCut;
    double density_slope = 0.0;  ///< ∂q0/∂ρ.
    double gradient_slope = 0.0; ///< (∂q0/∂|∇ρ|)/|∇ρ|.
};

LocalQ local_q(double rho, double grad2, double b, double C, bool slopes)
{
    LocalQ out;
    if (rho < kRhoCut)
        return out;
    const double rho2 = rho * rho;
    const double rho4 = rho2 * rho2;
    const double wp2 = 16.0 * kPi * rho;
    const double wg2 = 4.0 * C * (grad2 * grad2) / rho4;
    const double k = b * 3.0 * kPi * std::pow(rho / (9.0 * kPi), 1.0 / 6.0);
    const double w0 = std::sqrt(wg2 + wp2 / 3.0);
    const auto [value, dq0_dq] = internal::saturate(w0 / k, kRvv10QCut);
    out.q0 = std::max(value, kRvv10QMin);
    if (!slopes)
        return out;
    const double dw0_dn = 1.0 / (2.0 * w0) * (16.0 / 3.0 * kPi - 4.0 * wg2 / rho);
    const double dk_dn = k / (6.0 * rho);
    out.density_slope = dq0_dq * (1.0 / (k * k)) * (dw0_dn * k - dk_dn * w0);
    if (grad2 > kRhoCut)
        out.gradient_slope = dq0_dq * (1.0 / (2.0 * k * w0)) * 4.0 * wg2 / grad2;
    return out;
}

using Convolution = internal::NonlocalConvolution<rvv10_data::kNAlpha>;

/// Factor of ρ^{3/4} p_a(q0) in θ_a.
double theta_factor(double b) { return 1.0 / (3.0 * std::sqrt(kPi) * std::pow(b, 1.5) * std::pow(kPi, 0.75)); }

/// Potential of the convolved functions, without the constant β.
std::vector<double> potential_on_grid(const UniformGrid& grid, const std::vector<double>& rho,
                                      const std::vector<LocalQ>& q, const std::array<std::vector<double>, 3>& grad_rho,
                                      const std::vector<double>& spline, double factor, double beta, Convolution& u)
{
    constexpr int kN = rvv10_data::kNAlpha;
    const long npts = grid.npts();
    std::vector<double> v(rho.size(), 0.0);
    std::array<std::vector<double>, 3> flux;
    for (auto& component : flux)
        component.assign(rho.size(), 0.0);
#pragma omp parallel for schedule(static)
    for (long g = 0; g < npts; ++g)
    {
        double potential = 0.0;
        double h = 0.0;
        if (rho[g] > kRhoCut)
        {
            std::array<double, kN> p;  // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
            std::array<double, kN> dp; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
            palpha_and_deriv_at_q(rvv10_data::qmesh(), spline, kN, q[g].q0, p.data(), dp.data());
            const double root4 = std::sqrt(std::sqrt(rho[g]));
            const double power34 = root4 * root4 * root4;
            // A saturated q0 does not respond to the gradient.
            const double gradient_slope = q[g].q0 != kRvv10QCut ? q[g].gradient_slope : 0.0;
            for (int a = 0; a < kN; ++a)
            {
                const double value = u.function(a)[g];
                potential += value * (factor * 0.75 / root4 * p[a] + factor * power34 * dp[a] * q[g].density_slope);
                h += value * factor * power34 * dp[a] * gradient_slope;
            }
        }
        v[g] = 0.5 * potential + beta;
        for (int d = 0; d < 3; ++d)
            flux[d][g] = 0.5 * h * grad_rho[d][g];
    }
    const std::vector<double> divergence_of_flux = divergence(grid, flux);
    for (std::size_t g = 0; g < v.size(); ++g)
        v[g] -= divergence_of_flux[g];
    return v;
}

} // namespace

Rvv10Result rvv10_energy(const UniformGrid& grid, const std::vector<double>& rho,
                         const std::array<std::vector<double>, 3>& grad_rho, double b, double C, bool want_potential)
{
    using namespace rvv10_data;
    const long npts = grid.npts();
    if (std::cmp_not_equal(rho.size(), npts) ||
        std::ranges::any_of(grad_rho, [&](const auto& component) { return component.size() != rho.size(); }))
        throw std::runtime_error("rVV10: density size mismatch vs grid");
    internal::StageTimer timer("[gpw rVV10]");
    // Load the table here: an error must not start in a parallel region.
    const float* table = kernel_kaa();
    std::vector<double> spline;
    init_p_spline_d2(qmesh(), kNAlpha, spline);
    const double factor = theta_factor(b);
    const double beta = 0.03125 * std::pow(3.0 / (b * b), 0.75);

    std::vector<LocalQ> q(rho.size());
    Convolution theta(grid);
#pragma omp parallel for schedule(static)
    for (long g = 0; g < npts; ++g)
    {
        const double gx = grad_rho[0][g];
        const double gy = grad_rho[1][g];
        const double gz = grad_rho[2][g];
        q[g] = local_q(rho[g], gx * gx + gy * gy + gz * gz, b, C, want_potential);
        std::array<double, kNAlpha> p{};
        const bool occupied = !(rho[g] < kRhoCut);
        if (occupied)
            palpha_and_deriv_at_q(qmesh(), spline, kNAlpha, q[g].q0, p.data(), nullptr);
        const double scale = occupied ? factor * std::pow(rho[g], 0.75) : 0.0;
        for (int a = 0; a < kNAlpha; ++a)
            theta.function(a)[g] = scale * p[a];
    }
    timer.mark("functions");
    theta.transform();
    const double sum = theta.convolve(
        [table](double k, double* phi) { internal::interpolate_kernel<kNAlpha>(table, kNKpoints, kDeltaK, k, phi); },
        want_potential);
    timer.mark("convolution");

    double n_electrons = 0.0;
    for (const double density : rho)
        n_electrons += density;
    n_electrons *= grid.weight();
    Rvv10Result res;
    // rVV10 has another factor ½ than vdW-DF.
    res.e_kernel = 0.5 * (sum * (0.5 * grid.weight() / static_cast<double>(npts)));
    res.e_beta = beta * n_electrons;
    res.energy = res.e_kernel + res.e_beta;
    if (want_potential)
    {
        theta.transform_back();
        res.v_r = potential_on_grid(grid, rho, q, grad_rho, spline, factor, beta, theta);
        timer.mark("potential");
    }
    return res;
}

} // namespace ATV::cpu::gpw
