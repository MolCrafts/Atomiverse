/// @file cpu/gpw/internal/vdw_df.cpp
/// @brief RPS evaluation of vdW-DF (DRSLL / DF1) and vdW-DF2 (LMKLL / DF2).
///
/// Energy + self-consistent potential follow Soler et al.

#include "atomiverse/cpu/gpw/internal/vdw_df.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/grid_fft.h"
#include "atomiverse/cpu/gpw/internal/nonlocal_convolution.h"
#include "atomiverse/cpu/gpw/internal/rvv10.h"
#include "atomiverse/cpu/gpw/internal/stage_timer.h"
#include "atomiverse/cpu/gpw/internal/vdw_df_kernel_data.h"
#include "atomiverse/cpu/gpw/internal/vv10.h"

namespace ATV::cpu::gpw
{
namespace
{

// Perdew–Wang LDA constants used inside q₀.
constexpr double kPi = std::numbers::pi;
constexpr double kKfPref = 3.0936677262801355; // (3 π²)^{1/3}
constexpr double kRsPref = 0.6203504908994001; // (3/(4π))^{1/3}
constexpr double kLdaA = 0.031091;
constexpr double kLdaA1 = 0.2137;
constexpr double kLdaB1 = 7.5957;
constexpr double kLdaB2 = 3.5876;
constexpr double kLdaB3 = 1.6382;
constexpr double kLdaB4 = 0.49294;
constexpr double kRhoCut = 1e-12;
constexpr double kQMin = 1.0e-4; // soft floor

/// @brief Evaluate p_α(q) and optionally dp_α/dq (cubic splines; prefactor=1).
void palpha_and_deriv(double q, double* p_out, double* dp_out)
{
    using namespace vdw_df_data;
    const double* qm = qmesh();
    const float* spl = splines_arc();
    int alpha = 0;
    if (q > qm[kNAlpha - 1])
    {
        q = qm[kNAlpha - 1];
        alpha = kNAlpha - 2;
    }
    else if (q <= qm[0])
    {
        q = qm[0];
        alpha = 0;
    }
    else
    {
        for (alpha = 1; alpha < kNAlpha; ++alpha)
        {
            if (qm[alpha] >= q)
            {
                --alpha;
                break;
            }
        }
    }
    const double dq = q - qm[alpha];
    for (int beta = 0; beta < kNAlpha; ++beta)
    {
        const float* poly = spl + static_cast<std::ptrdiff_t>(beta * kNRegions + alpha) * kNPCoef;
        const auto c0 = static_cast<double>(poly[0]);
        const auto c1 = static_cast<double>(poly[1]);
        const auto c2 = static_cast<double>(poly[2]);
        const auto c3 = static_cast<double>(poly[3]);
        p_out[beta] = c0 + dq * (c1 + dq * (c2 + dq * c3));
        if (dp_out)
            dp_out[beta] = c1 + dq * (2.0 * c2 + dq * 3.0 * c3);
    }
}

/// Local wave vector q0 at one point, with the derivatives in the form that
/// the potential needs.
struct LocalQ
{
    double q0 = kVdwDfQCut;
    double density_slope = 0.0;  ///< ρ ∂q0/∂ρ.
    double gradient_slope = 0.0; ///< 2ρ ∂q0/∂|∇ρ|².
};

LocalQ local_q(double rho, double grad2, double zab, bool slopes)
{
    LocalQ out;
    if (rho < kRhoCut)
        return out;
    const double cbrt_rho = std::cbrt(rho);
    const double kF = kKfPref * cbrt_rho;
    const double rs = kRsPref / cbrt_rho;
    const double rs_sqr = rs * rs;
    const double rs_root2 = std::sqrt(rs);
    const double rho_sqr = rho * rho;
    const double gradient_correction = -zab / (36.0 * kF * rho_sqr) * grad2;
    const double LDA_1 = 8.0 * kPi / 3.0 * (kLdaA * (1.0 + kLdaA1 * rs));
    const double LDA_2 = 2.0 * kLdaA * (kLdaB1 * rs_root2 + kLdaB2 * rs + kLdaB3 * rs * rs_root2 + kLdaB4 * rs_sqr);
    const double q = kF + LDA_1 * std::log(1.0 + 1.0 / LDA_2) + gradient_correction;
    const auto [value, dq0_dq] = internal::saturate(q, kVdwDfQCut);
    out.q0 = std::max(value, kQMin);
    if (!slopes)
        return out;
    out.density_slope = dq0_dq * (kF / 3.0 - 7.0 / 3.0 * gradient_correction -
                                  8.0 * kPi / 9.0 * kLdaA * kLdaA1 * rs * std::log(1.0 + 1.0 / LDA_2) +
                                  LDA_1 / (LDA_2 * (1.0 + LDA_2)) *
                                      (2.0 * kLdaA *
                                       (kLdaB1 / 6.0 * rs_root2 + kLdaB2 / 3.0 * rs + kLdaB3 / 2.0 * rs * rs_root2 +
                                        2.0 * kLdaB4 / 3.0 * rs_sqr)));
    out.gradient_slope = rho * dq0_dq * 2.0 * (-zab) / (36.0 * kF * rho_sqr);
    return out;
}

using Convolution = internal::NonlocalConvolution<vdw_df_data::kNAlpha>;

/// Potential of the convolved functions (Soler): v = Σ_a u_a ∂θ_a/∂ρ − ∇·h.
std::vector<double> potential_on_grid(const UniformGrid& grid, const std::vector<LocalQ>& q,
                                      const std::array<std::vector<double>, 3>& grad_rho, Convolution& u)
{
    constexpr int kN = vdw_df_data::kNAlpha;
    const long npts = grid.npts();
    std::vector<double> v(q.size(), 0.0);
    std::array<std::vector<double>, 3> flux;
    for (auto& component : flux)
        component.assign(q.size(), 0.0);
#pragma omp parallel for schedule(static)
    for (long g = 0; g < npts; ++g)
    {
        std::array<double, kN> p;  // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
        std::array<double, kN> dp; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
        palpha_and_deriv(q[g].q0, p.data(), dp.data());
        // A saturated q0 does not respond to the gradient.
        const double gradient_slope = q[g].q0 != kVdwDfQCut ? q[g].gradient_slope : 0.0;
        double h = 0.0;
        for (int a = 0; a < kN; ++a)
        {
            const double value = u.function(a)[g];
            v[g] += value * (p[a] + dp[a] * q[g].density_slope);
            h += value * dp[a] * gradient_slope;
        }
        for (int d = 0; d < 3; ++d)
            flux[d][g] = h * grad_rho[d][g];
    }
    const std::vector<double> divergence_of_flux = divergence(grid, flux);
    for (std::size_t g = 0; g < v.size(); ++g)
        v[g] -= divergence_of_flux[g];
    return v;
}

/// Energy and optional potential with the gradient coefficient @p zab.
VdwDfResult evaluate(const UniformGrid& grid, const std::vector<double>& rho,
                     const std::array<std::vector<double>, 3>& grad_rho, double zab, bool want_potential)
{
    using namespace vdw_df_data;
    const long npts = grid.npts();
    if (std::cmp_not_equal(rho.size(), npts) ||
        std::ranges::any_of(grad_rho, [&](const auto& component) { return component.size() != rho.size(); }))
        throw std::runtime_error("vdW-DF: density size mismatch vs grid");
    internal::StageTimer timer("[gpw vdW-DF]");
    // Load the tables here: an error must not start in a parallel region.
    const float* table = kernel_kaa();
    (void)splines_arc();

    std::vector<LocalQ> q(rho.size());
    Convolution theta(grid);
#pragma omp parallel for schedule(static)
    for (long g = 0; g < npts; ++g)
    {
        const double gx = grad_rho[0][g];
        const double gy = grad_rho[1][g];
        const double gz = grad_rho[2][g];
        q[g] = local_q(rho[g], gx * gx + gy * gy + gz * gz, zab, want_potential);
        std::array<double, kNAlpha> p; // NOLINT(cppcoreguidelines-pro-type-member-init): filled below, hot path
        palpha_and_deriv(q[g].q0, p.data(), nullptr);
        for (int a = 0; a < kNAlpha; ++a)
            theta.function(a)[g] = rho[g] * p[a];
    }
    timer.mark("functions");
    theta.transform();
    const double sum = theta.convolve(
        [table](double k, double* phi) { internal::interpolate_kernel<kNAlpha>(table, kNKpoints, kDeltaK, k, phi); },
        want_potential);
    timer.mark("convolution");

    VdwDfResult res;
    res.energy = sum * (0.5 * grid.weight() / static_cast<double>(npts));
    if (want_potential)
    {
        theta.transform_back();
        res.v_r = potential_on_grid(grid, q, grad_rho, theta);
        timer.mark("potential");
    }
    return res;
}

} // namespace

VdwDfResult vdw_df_drsll(const UniformGrid& grid, const std::vector<double>& rho,
                         const std::array<std::vector<double>, 3>& grad_rho, bool potential)
{
    return evaluate(grid, rho, grad_rho, kVdwDf1Zab, potential);
}

VdwDfResult vdw_df_lmkll(const UniformGrid& grid, const std::vector<double>& rho,
                         const std::array<std::vector<double>, 3>& grad_rho, bool potential)
{
    return evaluate(grid, rho, grad_rho, kVdwDf2Zab, potential);
}

namespace internal
{
NonlocalGrid::NonlocalGrid(const UniformGrid& grid, std::optional<ATV::gpw::NonlocalCorrelation> functional)
    : grid_(grid), functional_(functional)
{
    if (functional == ATV::gpw::NonlocalCorrelation::vv10)
    {
        vv10_ = std::make_unique<Vv10>(grid);
        result_.v_r.reserve(grid.npts());
    }
}

NonlocalGrid::~NonlocalGrid() = default;

const NonlocalVdwOnGrid& NonlocalGrid::evaluate(const std::vector<double>& rho, bool potential)
{
    using ATV::gpw::NonlocalCorrelation;
    if (!functional_)
        throw std::logic_error("GPW: select a nonlocal functional before evaluating its grid");
    const auto kind = *functional_;
    if (kind == NonlocalCorrelation::vv10)
    {
        vv10_->evaluate(rho, potential, result_);
        return result_;
    }
    const auto gxyz = gradient(grid_, rho);
    if (kind == NonlocalCorrelation::rvv10)
    {
        auto r = rvv10_energy(grid_, rho, gxyz, kRvv10B, kRvv10C, potential);
        result_ = {r.energy, std::move(r.v_r)};
    }
    else
    {
        if (kind != NonlocalCorrelation::vdw_df && kind != NonlocalCorrelation::vdw_df2)
            throw std::invalid_argument("GPW: unknown nonlocal correlation functional");
        auto r = kind == NonlocalCorrelation::vdw_df ? vdw_df_drsll(grid_, rho, gxyz, potential)
                                                     : vdw_df_lmkll(grid_, rho, gxyz, potential);
        result_ = {r.energy, std::move(r.v_r)};
    }
    return result_;
}

void NonlocalGrid::finish(GpwResult& result, std::vector<double> rho)
{
    evaluate(rho, vv10_ != nullptr);
    result.energy_ha += result_.energy - result.e_disp;
    result.e_disp = result_.energy;
    if (vv10_)
    {
        result.vv10_shape = std::array{static_cast<std::size_t>(grid_.n[0]), static_cast<std::size_t>(grid_.n[1]),
                                       static_cast<std::size_t>(grid_.n[2])};
        result.vv10_density = std::move(rho);
        result.vv10_potential = std::move(result_.v_r);
    }
}
} // namespace internal
} // namespace ATV::cpu::gpw
