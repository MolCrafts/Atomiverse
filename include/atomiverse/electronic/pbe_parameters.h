/// @file electronic/pbe_parameters.h
/// @brief Immutable PBE-family model parameters shared by host and device XC.
#pragma once

#include <cmath>
#include <numbers>

namespace ATV::electronic
{

/// @brief Spin PBE point convention, independent of caller density projection.
enum class PbeEndpoint
{
    Native,
    LowDensity
};

/// @brief Exchange enhancement law paired with PW92-based correlation.
enum class ExchangeEnhancement
{
    Rational,
    Exponential,
    PW86
};

/// @brief Dimensionless parameters of PBE exchange and PW92-based correlation.
/// These are physical data, independent of grids, solvers and backend state.
/// Device kernels receive the selected parameters by value.
struct PbeParameters
{
    double mu;                       ///< Exchange gradient coefficient.
    double kappa;                    ///< Exchange enhancement bound.
    double beta;                     ///< Correlation gradient coefficient.
    ExchangeEnhancement enhancement; ///< Exchange law.
};

/// @brief Original PBE (Perdew, Burke and Ernzerhof, 1996).
inline constexpr PbeParameters kPbeParameters = {0.2195149727645171, 0.804, 0.06672455060314922,
                                                 ExchangeEnhancement::Rational};
/// @brief PBEsol (Perdew et al., 2008), with gradient-expansion exchange.
inline constexpr PbeParameters kPbeSolParameters = {10.0 / 81.0, 0.804, 0.046, ExchangeEnhancement::Rational};
/// @brief revPBE (Zhang and Yang, 1998), with the revised exchange bound.
inline constexpr PbeParameters kRevPbeParameters = {kPbeParameters.mu, 1.245, kPbeParameters.beta,
                                                    ExchangeEnhancement::Rational};
/// @brief RPBE (Hammer, Hansen and Norskov, 1999), exponential exchange.
inline constexpr PbeParameters kRpbeParameters = {kPbeParameters.mu, kPbeParameters.kappa, kPbeParameters.beta,
                                                  ExchangeEnhancement::Exponential};
/// @brief Original PW86 exchange (no μ or κ) with PBE correlation.
inline constexpr PbeParameters kPw86PbeParameters = {0.0, 0.0, kPbeParameters.beta, ExchangeEnhancement::PW86};

namespace internal
{
/// Slater exchange coefficient (3/4)(3/π)^{1/3}.
inline constexpr double kSlaterExchange = 0.7385587663820224;
/// Spin-channel density below which exchange vanishes: half the
/// closed-shell XC density floor 1e-12 of `cpu/xc`.
inline constexpr double kSpinExchangeDensityFloor = 0.5e-12;

// Exchange of one spin channel for every enhancement law of `params`
// (rational, exponential, PW86), with rho13 supplied by the caller so the
// CPU can reuse the cube root from correlation. Differentiate in t = s²,
// never in |∇ρ|. Molecular batches retain the analytic PW86 derivative.
template <bool small_gradient_mask = true>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline void gga_exchange_spin(double rho, double rho13, double sigma, double& energy, double& vrho, double& vsigma,
                                  PbeParameters params)
{
    if (rho < kSpinExchangeDensityFloor)
    {
        energy = vrho = vsigma = 0.0;
        return;
    }
    constexpr double pi = std::numbers::pi;
    const double cx = std::pow(2.0, 1.0 / 3.0) * kSlaterExchange;
    const double lda = -cx * (rho * rho13);
    const double kf = std::pow(6.0 * pi * pi, 1.0 / 3.0) * rho13;
    const double scale = 2.0 * kf * rho;
    const double dt_dsigma = 1.0 / (scale * scale);
    const double t = (sigma < 0.0 ? 0.0 : sigma) * dt_dsigma;

    double value = 0;
    double derivative = 0;
    const double mu = params.mu;
    const double kappa = params.kappa;
    if (params.enhancement == ExchangeEnhancement::PW86)
    {
        // PW86: at low density or gradient, mask only the gradient correction,
        // keeping Slater exchange.
        if (small_gradient_mask && (rho <= 1e-10 || sigma <= 1e-20))
        {
            value = 1.0;
            derivative = 0.0;
        }
        else
        {
            const double p = 1.0 + t * (1.296 + t * (14.0 + 0.2 * t));
            value = std::pow(p, 1.0 / 15.0);
            derivative = (value / p) * (1.296 + t * (28.0 + 0.6 * t)) / 15.0;
        }
    }
    else if (params.enhancement == ExchangeEnhancement::Exponential)
    {
        const double expm = std::exp(-mu * t / kappa);
        value = 1.0 + kappa * (1.0 - expm);
        derivative = mu * expm;
    }
    else
    {
        const double denom = 1.0 + mu * t / kappa;
        value = 1.0 + kappa - kappa / denom;
        derivative = mu / (denom * denom);
    }
    const double dt_drho = -(8.0 / 3.0) * t / rho;
    energy = lda * value;
    vrho = -(4.0 / 3.0) * cx * rho13 * value + lda * derivative * dt_drho;
    vsigma = lda * derivative * dt_dsigma;
}
} // namespace internal

} // namespace ATV::electronic
