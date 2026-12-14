/// @file cpu/xc/xc_internal.h
/// @brief Private declarations shared across the native XC translation units.
///
/// This header is internal to the native exchange-correlation engine
/// (`xc_functional.cpp` + `xc_gga.cpp`). It is NOT facade-public: the PW grid,
/// XC engine sources and libxc-parity tests include it. The public XC
/// scalar surface (`evaluate_xc`) and built-in batched provider live in
/// `xc_functional.h`; the extension contract is `electronic/xc_functional.h`.
///
/// It declares:
///   - the three semi-local building-block functionals added for the
///     B3LYP hybrid (`vwn_rpa_correlation`, `b88_exchange_spin`,
///     `lyp_correlation`); and
///   - the shared VWN Pade machinery (`VWN5Params`, `vwn5_F`,
///     `vwn5_dFdx`) reused by both `vwn5_correlation` and
///     `vwn_rpa_correlation`.
///
/// All formulas use atomic units (Hartree energy, Bohr length).
/// Complete functional operations return energy per volume [Hartree/Bohr^3]
/// and its density/gradient derivatives. Channel F(x) functions are pure
/// parameter-space intermediates, not complete functional outputs. Each
/// functional is spin-polarized and closed-shell-correct as the
/// `rho_alpha = rho_beta` limit of its spin-polarized expression.
#pragma once

namespace ATV {
namespace cpu {
namespace xc {

/// @brief Evaluate whole SIMD batches of restricted PBE in atomic units.
/// @param n Number of points in each array.
/// @param rho Total density [Bohr^-3].
/// @param grad Cartesian density gradients [Bohr^-4].
/// @param energy Energy density [Ha/Bohr^3].
/// @param potential Density derivative [Ha].
/// @param flux Cartesian gradient derivatives [Ha Bohr].
/// @return Points written, leaving the scalar tail to the caller.
int restricted_pbe_batches(int n, const double* rho, const double* const grad[3],
                           double* energy, double* potential,
                           double* const flux[3]);

/// @brief Parameter set for one channel of a VWN Pade-approximant
///        correlation functional (paramagnetic / ferromagnetic /
///        spin-stiffness).
///
/// Both VWN5 (`XC_LDA_C_VWN`, id 7) and VWN-RPA (`XC_LDA_C_VWN_RPA`,
/// id 8) share the same Pade functional form and differ only in these
/// four constants per channel.
struct VWN5Params {
    double A;  ///< Amplitude A, Hartree convention (A_Rydberg / 2).
    double x0; ///< Pade pole location x0 [sqrt(Bohr)].
    double b;  ///< Pade denominator linear coefficient.
    double c;  ///< Pade denominator constant term.
};

/// @brief VWN Pade-approximant correlation function F(x).
///
/// F(x) = A { ln(x^2 / X) + 2b/Q * arctan(Q/(2x+b))
///          - b*x0/X(x0) * [ ln((x-x0)^2 / X)
///                           + 2(b+2*x0)/Q * arctan(Q/(2x+b)) ] }
/// with X(x) = x^2 + b*x + c and Q = sqrt(4c - b^2).
///
/// @param x Wigner-Seitz square root, x = sqrt(r_s) [sqrt(Bohr)].
/// @param p VWN parameter set for the desired channel.
/// @return Channel correlation energy per electron [Hartree].
double vwn5_F(double x, const VWN5Params& p);

/// @brief Derivative dF/dx of the VWN Pade-approximant function.
/// @param x Wigner-Seitz square root, x = sqrt(r_s) [sqrt(Bohr)].
/// @param p VWN parameter set for the desired channel.
/// @return dF/dx [Hartree / sqrt(Bohr)].
double vwn5_dFdx(double x, const VWN5Params& p);

/// @brief RPA-parametrized Vosko-Wilk-Nusair LDA correlation
///        (libxc XC_LDA_C_VWN_RPA, id 8), spin-polarized.
///
/// Same Pade functional form as `vwn5_correlation` with the RPA
/// parameter columns of the VWN paper (Can. J. Phys. 58, 1200, 1980).
/// Closed-shell-correct as the `rho_a == rho_b` (zeta = 0) limit, where
/// it reduces to the paramagnetic Pade term.
///
/// @param rho_a Alpha spin density [electrons/Bohr^3].
/// @param rho_b Beta spin density [electrons/Bohr^3].
/// @param[out] fc   Correlation energy density [Hartree/Bohr^3].
/// @param[out] vc_a dfc/drho_alpha, alpha potential [Hartree].
/// @param[out] vc_b dfc/drho_beta, beta potential [Hartree].
void vwn_rpa_correlation(double rho_a, double rho_b, double& fc, double& vc_a,
                         double& vc_b);

/// @brief Becke-1988 GGA exchange for a single spin channel
///        (libxc XC_GGA_X_B88, id 106).
///
/// E_x = sum_sigma integral rho_sigma * eps_x^LDA(rho_sigma) * F(x_sigma),
/// with reduced gradient x_sigma = |grad rho_sigma| / rho_sigma^(4/3) and
/// Becke enhancement F(x) = 1 + (beta/C_x) x^2 / (1 + 6 beta x asinh(x)),
/// beta = 0.0042. An empty spin channel
/// (`rho_s` below the per-spin density floor) returns exactly zero on
/// all three channels, matching libxc.
///
/// @param rho_s    Spin density for this channel [electrons/Bohr^3].
/// @param sigma_ss |grad rho_sigma|^2 for this channel [e^2/Bohr^8].
/// @param[out] ex_s      Exchange energy density per volume for this
///                       spin channel, rho_s*eps_x [Hartree/Bohr^3].
/// @param[out] vrho_s    d(rho_s*eps_x)/drho_s, exchange potential
///                       [Hartree].
/// @param[out] vsigma_ss d(rho_s*eps_x)/dsigma_ss [Hartree*Bohr^5].
/// @param beta     B88 beta (default 0.0042; optB88-vdW uses 0.003368671161).
/// @param gamma    B88 gamma (default 6.0; optB88-vdW uses 6.981317007977318).
void b88_exchange_spin(double rho_s, double sigma_ss, double& ex_s,
                       double& vrho_s, double& vsigma_ss, double beta = 0.0042,
                       double gamma = 6.0);

/// @brief Iikura short-range B88 exchange for one spin channel.
/// The erf partition uses a = mu/(2 k_GGA), with the B88 enhancement in
/// k_GGA. Returns energy per volume and analytic rho/sigma derivatives.
/// mu is in inverse Bohr; zero recovers full B88 exchange.
void b88_short_range_exchange_spin(double rho_s, double sigma_ss, double mu,
                                   double& ex_s, double& vrho_s,
                                   double& vsigma_ss);

/// @brief Lee-Yang-Parr GGA correlation (libxc XC_GGA_C_LYP, id 131),
///        spin-polarized, in the Miehlich-Savin-Stoll-Preuss closed form.
///
/// Empirical constants a = 0.04918, b = 0.132, c = 0.2533, d = 0.349
/// (Lee-Yang-Parr, Phys. Rev. B 37, 785 (1988); Miehlich et al.,
/// Chem. Phys. Lett. 157, 200 (1989)). Closed-shell-correct as the
/// `rho_a == rho_b`, `sigma_aa == sigma_ab == sigma_bb` limit.
///
/// @param rho_a    Alpha spin density [electrons/Bohr^3].
/// @param rho_b    Beta spin density [electrons/Bohr^3].
/// @param sigma_aa |grad rho_alpha|^2 [e^2/Bohr^8].
/// @param sigma_ab grad rho_alpha . grad rho_beta [e^2/Bohr^8].
/// @param sigma_bb |grad rho_beta|^2 [e^2/Bohr^8].
/// @param[out] fc        Correlation energy density [Hartree/Bohr^3].
/// @param[out] vc_a      dfc/drho_alpha [Hartree].
/// @param[out] vc_b      dfc/drho_beta [Hartree].
/// @param[out] vsigma_aa dfc/dsigma_aa [Hartree*Bohr^5].
/// @param[out] vsigma_ab dfc/dsigma_ab [Hartree*Bohr^5].
/// @param[out] vsigma_bb dfc/dsigma_bb [Hartree*Bohr^5].
void lyp_correlation(double rho_a, double rho_b, double sigma_aa,
                     double sigma_ab, double sigma_bb, double& fc, double& vc_a,
                     double& vc_b, double& vsigma_aa, double& vsigma_ab,
                     double& vsigma_bb);

} // namespace xc
} // namespace cpu
} // namespace ATV
