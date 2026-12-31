/// @file electronic/vwn5_endpoint.h
/// @brief Slater + VWN5 LSDA point law shared by the CPU XC engine and the
///        CUDA LSDA kernels, with its continuation through an empty channel.
///        Engine-private (`internal`): not an extension or user entry point.
///
/// VWN5: S. H. Vosko, L. Wilk and M. Nusair, Can. J. Phys. 58, 1200 (1980),
/// parametrization V. Channel constants in Hartree (A_Ha = A_Ry / 2) and the
/// spin-interpolation law of VWN5.
///
/// Signed continuation. Methfessel–Paxton quasi-occupations are signed, so a
/// spin density ρ_σ(r) built from them can be negative where the channel is
/// nearly empty. With a ≥ 0 the majority sample and b the minority sample,
/// the point energy per volume is
///
///   e(a, b) = e_LSDA(a, b)                              for b ≥ 0,
///   e(a, b) = e_LSDA(a, 0) + b ∂_b e_LSDA(a, 0)         for b < 0,
///
/// the first-order Taylor continuation of the same energy through b = 0, and
/// both potentials differentiate that energy:
///
///   v_b = ∂_b e_LSDA(a, 0),   v_a = ∂_a e_LSDA(a, 0) + b ∂_a ∂_b e_LSDA(a, 0).
///
/// The mixed derivative is analytic (`VwnSpin::minority_slope`). At b = 0 the
/// minority potential is the finite one-sided limit ∂_b e_LSDA(a, 0), not 0.
/// The vacuum test and the energy-per-particle normalization use the
/// projected densities max(ρ_σ, 0) (`ProjectedSpinDensity`).
#pragma once

#include "atomiverse/electronic/pbe_parameters.h"

#include <cmath>
#include <numbers>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_VWN_HD __host__ __device__
#else
#define ATV_VWN_HD
#endif

namespace ATV::electronic::internal
{

/// @brief Total projected density below which a point is vacuum [Bohr^-3].
///        Same cutoff as `cpu::xc::evaluate_xc` (`rho < 1e-12`).
inline constexpr double kXcVacuumDensity = 1e-12;
/// @brief Per-spin density floor of LDA correlation inputs (VWN5, PW92)
///        [Bohr^-3].
inline constexpr double kSpinDensityFloor = 1e-15;
/// @brief Floor for |grad rho_s|^2 [Bohr^-8], the density floor to the power
/// 8/3.
inline constexpr double kSpinSigmaFloor = 1e-40;
/// @brief 2^{1/3}.
inline constexpr double kCubeRootTwo = 1.2599210498948732;
/// @brief Denominator 2(2^{1/3} − 1) of the spin interpolation f(ζ).
inline constexpr double kSpinInterpolationDenominator = 2 * (kCubeRootTwo - 1);
/// @brief f''(0) = 4 / (9 (2^{1/3} − 1)) of the spin interpolation.
inline constexpr double kSpinInterpolationCurvature = 8 / (9 * kSpinInterpolationDenominator);

/// @brief One VWN Padé channel in x = sqrt(r_s), Hartree convention.
///
/// F(x) = A { ln(x²/X) + 2b/Q atan(Q/(2x+b))
///           − b x0/X(x0) [ ln((x−x0)²/X) + 2(b+2x0)/Q atan(Q/(2x+b)) ] }
/// with X(x) = x² + bx + c and Q = sqrt(4c − b²).
struct VwnChannel
{
    double A;  ///< Amplitude [Ha] (A_Ry / 2).
    double x0; ///< Padé pole [Bohr^{1/2}].
    double b;  ///< Padé linear coefficient [Bohr^{1/2}].
    double c;  ///< Padé constant [Bohr].

    /// @brief Channel energy per electron F(x).
    /// @param x sqrt(r_s) [Bohr^{1/2}].
    /// @return F(x) [Ha].
    template <class T>
    [[nodiscard]] ATV_VWN_HD T energy(T x) const
    {
        const T X = x * x + b * x + c;
        const double X0 = x0 * x0 + b * x0 + c;
        const double Q = std::sqrt(4.0 * c - b * b);
        using std::atan2;
        using std::log;
        const T angle = atan2(T(Q), 2.0 * x + b);
        return A * (log(x * x / X) + 2.0 * b / Q * angle -
                    b * x0 / X0 * (log((x - x0) * (x - x0) / X) + 2.0 * (b + 2.0 * x0) / Q * angle));
    }

    /// @brief First derivative dF/dx; (2x+b)² + Q² = 4X cancels Q.
    /// @param x sqrt(r_s) [Bohr^{1/2}].
    /// @return dF/dx [Ha Bohr^{-1/2}].
    template <class T>
    [[nodiscard]] ATV_VWN_HD T radial(T x) const
    {
        const T X = x * x + b * x + c;
        const double X0 = x0 * x0 + b * x0 + c;
        const T dlog = 2.0 / (x - x0) - (2.0 * x + b) / X;
        return A * (2.0 / x - (2.0 * x + b) / X - b / X - b * x0 / X0 * (dlog - (b + 2.0 * x0) / X));
    }

    /// @brief Second derivative d²F/dx².
    /// @param x sqrt(r_s) [Bohr^{1/2}].
    /// @return d²F/dx² [Ha Bohr^{-1}].
    [[nodiscard]] ATV_VWN_HD double curvature(double x) const
    {
        const double X = x * x + b * x + c;
        const double X0 = x0 * x0 + b * x0 + c;
        const auto term = [&](double offset) {
            return -2 / ((x - offset) * (x - offset)) - 2 / X + 2 * (x + b + offset) * (2 * x + b) / (X * X);
        };
        return A * (term(0) - b * x0 / X0 * term(x0));
    }
};

/// @brief VWN5 paramagnetic channel (ζ = 0).
inline constexpr VwnChannel kVwnPara{0.0310907, -0.10498, 3.72744, 12.9352};
/// @brief VWN5 ferromagnetic channel (ζ = 1).
inline constexpr VwnChannel kVwnFerro{0.01554535, -0.32500, 7.06042, 18.0578};
/// @brief VWN5 spin stiffness α_c (A_Ry = −1/(3π²)).
inline constexpr VwnChannel kVwnStiffness{-1.0 / (6.0 * std::numbers::pi * std::numbers::pi), -0.0047584, 1.13107,
                                          13.0045};

/// @brief Spin interpolation f(ζ) and f'(ζ) from 1 ± ζ and their cube roots.
/// @param za 1 + ζ.
/// @param zb 1 − ζ.
/// @param a13 cbrt(za).
/// @param b13 cbrt(zb).
/// @param f f(ζ) = [(1+ζ)^{4/3} + (1−ζ)^{4/3} − 2] / [2(2^{1/3} − 1)].
/// @param df f'(ζ).
template <class T>
ATV_VWN_HD inline void spin_interpolation(T za, T zb, T a13, T b13, T& f, T& df)
{
    f = (za * a13 + zb * b13 - 2) / kSpinInterpolationDenominator;
    df = (4.0 / 3.0) * (a13 - b13) / kSpinInterpolationDenominator;
}

/// @brief VWN5 spin blend of the three channels at one polarization ζ.
template <class T>
struct VwnSpinBlend
{
    T zeta;          ///< Polarization ζ.
    T fz;            ///< f(ζ).
    T dfz;           ///< f'(ζ).
    double fpp_zero; ///< f''(0).

    /// @brief One value per channel (para, ferro, stiffness).
    struct Channels
    {
        T para, ferro, spin;
    };

    /// @brief VWN5 correlation energy per electron and both potentials.
    ///
    /// Densities are floored at `kSpinDensityFloor`. With `lsda`, an
    /// exactly empty channel takes 1 ± ζ as 2ρ_σ/ρ, avoiding cancellation;
    /// CAM uses these direct fractions throughout the polarization range.
    /// SIMD batches are LSDA interior points only, with both densities at
    /// least kSpinDensityFloor and no empty-channel derivative.
    /// @param ra Alpha density [Bohr^-3], ≥ 0.
    /// @param rb Beta density [Bohr^-3], ≥ 0.
    /// @param alpha Alpha potential v_c^α [Ha] (output).
    /// @param beta Beta potential v_c^β [Ha] (output).
    /// @param slope If non-null, ∂v_c^β/∂ρ_α [Ha Bohr^3] at rb = 0 (output).
    /// @return ε_c [Ha].
    template <bool lsda>
    ATV_VWN_HD static T correlation(T ra, T rb, T& alpha, T& beta, double* slope = nullptr)
    {
        using std::cbrt;
        using std::sqrt;
        T up = ra;
        T down = rb;
        if constexpr (std::is_same_v<T, double>)
        {
            up = ra < kSpinDensityFloor ? kSpinDensityFloor : ra;
            down = rb < kSpinDensityFloor ? kSpinDensityFloor : rb;
        }
        const T rho = up + down;
        const T z = (up - down) / rho;
        T za = 1.0 + z;
        T zb = 1.0 - z;
        T x;
        T a13;
        T b13;
        if constexpr (std::is_same_v<T, double>)
        {
            x = sqrt(std::pow(3.0 / (4.0 * std::numbers::pi * rho), 1.0 / 3.0));
            if (!lsda || ra == 0)
                za = 2 * up / rho;
            if (!lsda || rb == 0)
                zb = 2 * down / rho;
            a13 = z == 0 ? 1 : cbrt(za);
            b13 = z == 0 ? 1 : cbrt(zb);
        }
        else
        {
            // The batch caller excludes empty and sub-floor channels.
            static_assert(lsda);
            x = sqrt(cbrt(3.0 / (4.0 * std::numbers::pi * rho)));
            a13 = cbrt(za);
            b13 = cbrt(zb);
        }
        // Constant-expression copies: device code cannot odr-use the
        // namespace-scope channel objects.
        constexpr VwnChannel para = kVwnPara;
        constexpr VwnChannel ferro = kVwnFerro;
        constexpr VwnChannel stiffness = kVwnStiffness;
        VwnSpinBlend spin{z, T(0.0), T(0.0), kSpinInterpolationCurvature};
        spin_interpolation(za, zb, a13, b13, spin.fz, spin.dfz);
        const Channels energy{para.energy(x), ferro.energy(x), stiffness.energy(x)};
        const Channels radial{para.radial(x), ferro.radial(x), stiffness.radial(x)};
        const T epsilon = spin.interpolate(energy);
        const T dec_dx = spin.interpolate(radial);
        // (r_s/3) ∂ε/∂r_s = (x/6) ∂ε/∂x.
        const T common = epsilon - x / 6.0 * dec_dx;
        const T angular = spin.angular_derivative(energy);
        alpha = common - (z - 1.0) * angular;
        beta = common - (z + 1.0) * angular;
        if constexpr (std::is_same_v<T, double>)
        {
            if (slope)
            {
                *slope = spin.minority_slope(rho, x, zb, a13, b13, dec_dx, energy, radial,
                                             {para.curvature(x), ferro.curvature(x), stiffness.curvature(x)});
            }
        }
        return epsilon;
    }

    /// @brief ε = para + spin f/f''(0) (1 − ζ⁴) + (ferro − para) f ζ⁴.
    /// @param values Channel values (energies or their x-derivatives).
    /// @return The blended value.
    [[nodiscard]] ATV_VWN_HD T interpolate(Channels values) const
    {
        const auto [para, ferro, spin] = values;
        const T z4 = zeta * zeta * zeta * zeta;
        return para + spin * fz / fpp_zero * (1.0 - z4) + (ferro - para) * fz * z4;
    }

    /// @brief ∂/∂ζ of `interpolate`.
    /// @param values Channel values.
    /// @return The ζ derivative of the blend.
    [[nodiscard]] ATV_VWN_HD T angular_derivative(Channels values) const
    {
        const auto [para, ferro, spin] = values;
        const T z4 = zeta * zeta * zeta * zeta;
        const T dz4 = 4 * zeta * zeta * zeta;
        return spin / fpp_zero * (dfz * (1 - z4) - fz * dz4) + (ferro - para) * (dfz * z4 + fz * dz4);
    }

    /// @brief Mixed derivative ∂v_c^β/∂ρ_α at an empty beta channel.
    /// @param rho Floored total density [Bohr^-3].
    /// @param root x = sqrt(r_s).
    /// @param tail 1 − ζ.
    /// @param root_a cbrt(1 + ζ).
    /// @param root_b cbrt(1 − ζ).
    /// @param dec_dx ∂ε_c/∂x.
    /// @param energy Channel energies.
    /// @param radial Channel x-derivatives.
    /// @param curvature Channel second x-derivatives.
    /// @return ∂v_c^β/∂ρ_α [Ha Bohr^3].
    [[nodiscard]] ATV_VWN_HD double minority_slope(double rho, double root, double tail, double root_a, double root_b,
                                                   double dec_dx, Channels energy, Channels radial,
                                                   Channels curvature) const
    {
        const double mixed = angular_derivative(radial);
        const double z4 = zeta * zeta * zeta * zeta;
        const double dz4 = 4 * zeta * zeta * zeta;
        const double radial2 = interpolate(curvature);
        const double weighted = fpp_zero / 2 * (tail / (root_a * root_a) + root_b);
        const double stiffness = energy.spin / fpp_zero;
        const double contrast = energy.ferro - energy.para - stiffness;
        const double angular =
            weighted * (stiffness + contrast * z4) + tail * contrast * (2 * dfz * dz4 + 12 * fz * zeta * zeta);
        return (-root / 6 * (5 * dec_dx / 6 - root * radial2 / 6 - (1 + zeta) * mixed) - tail * root * mixed / 6 -
                (1 + zeta) * angular) /
               rho;
    }
};

using VwnSpin = VwnSpinBlend<double>;

/// @brief Projected spin densities max(ρ_σ, 0) of one signed sample.
///
/// The projection defines the vacuum test and the normalization of energy
/// per particle; the signed samples still enter the energy variation.
struct ProjectedSpinDensity
{
    double alpha; ///< max(ρ_α, 0) [Bohr^-3].
    double beta;  ///< max(ρ_β, 0) [Bohr^-3].

    /// @brief Project one signed sample.
    /// @param a Signed alpha density [Bohr^-3].
    /// @param b Signed beta density [Bohr^-3].
    ATV_VWN_HD ProjectedSpinDensity(double a, double b) : alpha(a < 0 ? 0 : a), beta(b < 0 ? 0 : b) {}

    /// @brief Projected total density.
    /// @return max(ρ_α, 0) + max(ρ_β, 0) [Bohr^-3].
    [[nodiscard]] ATV_VWN_HD double total() const { return alpha + beta; }
    /// @brief Whether the point is vacuum.
    /// @return total() < kXcVacuumDensity.
    [[nodiscard]] ATV_VWN_HD bool vacuum() const { return total() < kXcVacuumDensity; }
};

/// @brief LSDA energy and potentials of one point.
struct LsdaPoint
{
    double energy_density; ///< e [Ha Bohr^-3].
    double vrho_alpha;     ///< ∂e/∂ρ_α [Ha].
    double vrho_beta;      ///< ∂e/∂ρ_β [Ha].
};

/// @brief Slater + VWN5 LSDA at a point with at most one channel ≤ 0,
///        continued linearly through the empty channel (see file comment).
/// @param alpha Signed alpha density [Bohr^-3].
/// @param beta Signed beta density [Bohr^-3]. The projected total must not
///        be vacuum (`ProjectedSpinDensity::vacuum`).
/// @return Energy per volume and both potentials of the continued energy.
ATV_VWN_HD inline LsdaPoint signed_lsda_point(double alpha, double beta)
{
    const bool swap = alpha <= 0;
    const double a = swap ? beta : alpha;
    const double b = swap ? alpha : beta;
    const double occupied = b > 0 ? b : 0;
    double va = 0;
    double vb = 0;
    double slope = 0;
    const double ec = VwnSpin::correlation<true>(a, occupied, va, vb, b < 0 ? &slope : nullptr);
    constexpr double cx = -kSlaterExchange * kCubeRootTwo;
    const double ex_a = cx * std::cbrt(a);
    const double ex_b = cx * std::cbrt(occupied);
    double energy = (a + occupied) * ec + a * ex_a + occupied * ex_b;
    va += (4.0 / 3.0) * ex_a;
    vb += (4.0 / 3.0) * ex_b;
    if (b < 0)
    {
        energy += b * vb;
        va += b * slope;
    }
    return {energy, swap ? vb : va, swap ? va : vb};
}

} // namespace ATV::electronic::internal

#undef ATV_VWN_HD
