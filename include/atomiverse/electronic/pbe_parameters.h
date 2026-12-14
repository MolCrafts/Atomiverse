/// @file electronic/pbe_parameters.h
/// @brief Immutable PBE-family model parameters shared by host and device XC.
#pragma once

#include <cmath>

namespace ATV::electronic {

/// @brief Exchange enhancement law paired with PW92-based correlation.
enum class ExchangeEnhancement { Rational, Exponential, PW86 };

/// @brief Dimensionless parameters of PBE exchange and PW92-based correlation.
/// These are physical data, independent of grids, solvers and backend state.
/// Device kernels receive the selected parameters by value.
struct PbeParameters {
    double mu;                      ///< Exchange gradient coefficient.
    double kappa;                   ///< Exchange enhancement bound.
    double beta;                    ///< Correlation gradient coefficient.
    ExchangeEnhancement enhancement; ///< Exchange law.
};

/// @brief Original PBE (Perdew, Burke and Ernzerhof, 1996).
inline constexpr PbeParameters kPbeParameters = {
    0.2195149727645171, 0.804, 0.06672455060314922,
    ExchangeEnhancement::Rational};
/// @brief PBEsol (Perdew et al., 2008), with gradient-expansion exchange.
inline constexpr PbeParameters kPbeSolParameters = {
    10.0 / 81.0, 0.804, 0.046, ExchangeEnhancement::Rational};
/// @brief revPBE (Zhang and Yang, 1998), with the revised exchange bound.
inline constexpr PbeParameters kRevPbeParameters = {
    kPbeParameters.mu, 1.245, kPbeParameters.beta, ExchangeEnhancement::Rational};
/// @brief RPBE (Hammer, Hansen and Norskov, 1999), exponential exchange.
inline constexpr PbeParameters kRpbeParameters = {
    kPbeParameters.mu, kPbeParameters.kappa, kPbeParameters.beta,
    ExchangeEnhancement::Exponential};
/// @brief Original PW86 exchange (no μ or κ) with PBE correlation.
inline constexpr PbeParameters kPw86PbeParameters = {
    0.0, 0.0, kPbeParameters.beta, ExchangeEnhancement::PW86};

namespace internal {
// QE 7.6 XClib/qe_funct_exch_gga.f90, PW86. Differentiate with
// respect to t = s² to avoid division by the gradient at uniform density.
#ifdef __CUDACC__
__host__ __device__
#endif
inline void pw86_enhancement(double rho_s, double sigma_ss, double t,
                             double& value, double& derivative) {
    // QE gcx_spin masks only the gradient correction, keeping Slater exchange.
    if (rho_s <= 1e-10 || sigma_ss <= 1e-20) {
        value = 1.0;
        derivative = 0.0;
        return;
    }
    const double p = 1.0 + t * (1.296 + t * (14.0 + 0.2 * t));
    value = std::pow(p, 1.0 / 15.0);
    derivative = (value / p) * (1.296 + t * (28.0 + 0.6 * t)) / 15.0;
}
} // namespace internal

} // namespace ATV::electronic
