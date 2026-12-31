/// @file core/planewave/internal/d3.h
/// @brief Host/device kernels of periodic PBE-D3 (plane-wave dispersion).
///
/// Method of Grimme, Antony, Ehrlich and Krieg, J. Chem. Phys. 132, 154104
/// (2010) and Grimme, Ehrlich and Goerigk, J. Comput. Chem. 32, 1456 (2011).
/// Reference data come from the shared tables
/// (`core/dispersion/dftd3_parameters.h`), condensed per species pair into
/// `D3Pair`. Lengths are Bohr, energies Hartree. Every derivative is taken with
/// respect to a *squared* distance.
#pragma once

#include <cfloat>
#include <cmath>

#include "atomiverse/core/planewave/dispersion.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_D3_HD __host__ __device__
#else
#define ATV_D3_HD
#endif

namespace ATV::pw::internal::d3
{

/// @brief Squared pair cutoff [Bohr²] (9000 Bohr²).
inline constexpr double kPairCutoff2 = 9000;
/// @brief Coordination and three-body cutoff [Bohr] (1600 Bohr², also the
///        cutoff of every ATM triangle edge).
inline constexpr double kCoordinationCutoff = 40;
/// @brief Squared coordination cutoff [Bohr²].
inline constexpr double kCoordinationCutoff2 = kCoordinationCutoff * kCoordinationCutoff;
/// @brief Coordination-number steepness k1 (dimensionless).
inline constexpr double kK1 = 16;
/// @brief Gaussian C6-interpolation exponent k3 (dimensionless).
inline constexpr double kK3 = -4;
/// @brief Weight sum below which `getc6` takes the nearest reference.
inline constexpr double kWeightFloor = 1e-99;
/// @brief Largest number of reference C6 values per species pair (five
///        reference coordination numbers per element).
inline constexpr int kMaxReferences = 25;

/// @brief PBE zero-damping parameters.
struct ZeroDamping
{
    static constexpr double s6 = 1;      ///< C6 scale.
    static constexpr double s8 = 0.722;  ///< C8 scale.
    static constexpr double rs6 = 1.217; ///< C6 radius scale.
    static constexpr double rs8 = 1;     ///< C8 radius scale.
    static constexpr int alpha6 = 14;    ///< C6 damping exponent.
    static constexpr int alpha8 = 16;    ///< C8 damping exponent.
};
/// @brief PBE Becke–Johnson parameters.
struct BjDamping
{
    static constexpr double s6 = 1;      ///< C6 scale.
    static constexpr double s8 = 0.7875; ///< C8 scale.
    static constexpr double a1 = 0.4289; ///< Radius slope (dimensionless).
    static constexpr double a2 = 4.4407; ///< Radius offset [Bohr].
};
/// @brief Three-body (ATM) parameters: radius scale s_r,3 = 4/3 and damping
///        exponent α = 16 of the 2010 paper; C9 = −√(C6ij C6ik C6jk).
struct AtmDamping
{
    static constexpr double radius_scale = 4.0 / 3.0; ///< s_r,3.
    static constexpr double alpha = 16;               ///< Damping exponent.
};

/// @brief Reference data of one ordered species pair (left, right).
struct D3Pair
{
    double covalent;              ///< Sum of the k2-scaled covalent radii [Bohr].
    double radius;                ///< Cutoff radius R0 [Bohr].
    double ratio;                 ///< C8/C6 = 3 r2r4_left r2r4_right (dimensionless).
    int count;                    ///< Number of reference states.
    double c6[kMaxReferences];    ///< Reference C6 [Ha Bohr⁶].
    double left[kMaxReferences];  ///< Reference CN of the left species.
    double right[kMaxReferences]; ///< Reference CN of the right species.
};

/// @brief Coordination weight of one neighbour and its slope.
struct Coordination
{
    double weight; ///< 1/(1+exp(−k1 (Rcov/r − 1))).
    double slope;  ///< (1/r) d weight / d r = 2 d weight / d r² [Bohr⁻²].
};

/// @brief Interpolated C6 and its derivatives in the two coordination numbers.
struct Coefficient
{
    double value;  ///< C6 [Ha Bohr⁶].
    double first;  ///< ∂C6/∂CN_left.
    double second; ///< ∂C6/∂CN_right.
};

/// @brief An energy kernel and its derivatives in squared edge lengths.
struct Term
{
    double energy;        ///< Energy per unit C6 (pairs) or per C9 (ATM).
    double derivative[3]; ///< ∂energy/∂r² per edge (pairs use entry 0).
};

/// @brief Coordination weight `pbcncoord` of one neighbour.
/// @param covalent Sum of the scaled covalent radii [Bohr].
/// @param squared Squared distance [Bohr²], > 0.
/// @return Weight and slope.
ATV_D3_HD inline Coordination coordination(double covalent, double squared)
{
    const double distance = std::sqrt(squared);
    const double weight = 1 / (1 + std::exp(-kK1 * (covalent / distance - 1)));
    return {weight, -kK1 * covalent * weight * (1 - weight) / (squared * distance)};
}

/// @brief Interpolated C6 `getc6` and its CN derivatives `get_dC6_dCNij`.
///
/// Gaussian weights exp(k3 |CN − CN_ref|²); when they underflow the nearest
/// reference is taken with zero derivatives.
/// @param pair Reference data of the ordered species pair.
/// @param cn_left Coordination number of the left atom.
/// @param cn_right Coordination number of the right atom.
/// @return C6 [Ha Bohr⁶] and its two derivatives.
ATV_D3_HD inline Coefficient interpolate(const D3Pair& pair, double cn_left, double cn_right)
{
    double nearest = DBL_MAX;
    double fallback = 0;
    Coefficient total{};
    Coefficient weight{};
    for (int ref = 0; ref < pair.count; ++ref)
    {
        const double dx = cn_left - pair.left[ref];
        const double dy = cn_right - pair.right[ref];
        const double distance = dx * dx + dy * dy;
        const double value = pair.c6[ref];
        if (distance < nearest)
        {
            nearest = distance;
            fallback = value;
        }
        const double factor = std::exp(kK3 * distance);
        weight.value += factor;
        weight.first += 2 * kK3 * dx * factor;
        weight.second += 2 * kK3 * dy * factor;
        total.value += factor * value;
        total.first += 2 * kK3 * dx * factor * value;
        total.second += 2 * kK3 * dy * factor * value;
    }
    if (weight.value < kWeightFloor)
        return {fallback, 0, 0};
    const double value = total.value / weight.value;
    return {value, (total.first - value * weight.first) / weight.value,
            (total.second - value * weight.second) / weight.value};
}

/// @brief x³.
/// @param value x.
/// @return x³.
ATV_D3_HD inline double cube(double value) { return value * value * value; }

/// @brief Two-body energy per unit C6 (`pbcedisp`) and its r² derivative.
/// @param damping Zero or Becke–Johnson damping.
/// @param squared Squared distance r² [Bohr²].
/// @param radius Cutoff radius R0 [Bohr] (zero damping).
/// @param ratio C8/C6 (dimensionless).
/// @return Energy [Ha / (Ha Bohr⁶)] and ∂/∂r² in `derivative[0]`.
ATV_D3_HD inline Term pair(D3Damping damping, double squared, double radius, double ratio)
{
    const double sixth = cube(squared);
    const double eighth = sixth * squared;
    if (damping == D3Damping::bj)
    {
        using P = BjDamping;
        const double length = P::a1 * std::sqrt(ratio) + P::a2;
        const double shift = length * length;
        const double inv6 = 1 / (sixth + cube(shift));
        const double inv8 = 1 / (eighth + cube(shift) * shift);
        const double scale = P::s8 * ratio;
        return {-P::s6 * inv6 - scale * inv8,
                {(3 * P::s6 * sixth * inv6 * inv6 + 4 * scale * eighth * inv8 * inv8) / squared}};
    }
    using P = ZeroDamping;
    static_assert(P::alpha6 == 14 && P::alpha8 == 16, "the powers below are (R0/r)^alpha6 and (R0/r)^alpha8");
    const double base = radius * radius / squared; // (R0/r)²
    const double scaled6 = base * P::rs6 * P::rs6;
    const double scaled8 = base * P::rs8 * P::rs8;
    const double power6 = scaled6 * cube(scaled6) * cube(scaled6); // ^7
    const double power8 = cube(scaled8) * cube(scaled8) * scaled8 * scaled8;
    const double damp6 = 1 / (1 + 6 * power6);
    const double damp8 = 1 / (1 + 6 * power8);
    const double term6 = P::s6 * damp6 / sixth;
    const double term8 = P::s8 * ratio * damp8 / eighth;
    // d/dr² of damp/r^n = (damp/r^n)/r² (α/2 (1 − damp) − n/2).
    return {-term6 - term8,
            {-(term6 * (P::alpha6 / 2.0 * (1 - damp6) - 3) + term8 * (P::alpha8 / 2.0 * (1 - damp8) - 4)) / squared}};
}

/// @brief Three-body ATM energy per unit C9 (`pbcthreebody`) and its
///        derivatives in the three squared edges.
///
/// For squared edges x, y, z: P = xyz, B = (y+z−x)(x+z−y)(x+y−z),
/// U = 1 + 3B/(8P) (the 3 cos·cos·cos + 1 angular factor without inverse
/// cosines), A = U/P^(3/2), damping f = 1/(1 + 6 (s_r,3 R̄0/r̄)^α) with
/// geometric means r̄, R̄0.
/// @param first Squared edge ij [Bohr²].
/// @param second Squared edge ik [Bohr²].
/// @param third Squared edge jk [Bohr²].
/// @param power Dimensionless damping power (s_r,3 R̄0/r̄)^α.
/// @return f·A and ∂(f·A)/∂edge² for each edge.
ATV_D3_HD inline Term triangle_with_power(double first, double second, double third, double power)
{
    using P = AtmDamping;
    constexpr double angular = 3.0 / 8.0;
    const double product = first * second * third;
    const double scale = 1 / (product * std::sqrt(product));
    const double damping = 1 / (1 + 6 * power);
    const double edges[] = {first, second, third};
    const double opposite[] = {second + third - first, first + third - second, first + second - third};
    const double numerator = opposite[0] * opposite[1] * opposite[2];
    const double angle = 1 + angular * numerator / product;
    Term result{scale * damping * angle, {}};
    for (int axis = 0; axis < 3; ++axis)
    {
        const double other = opposite[(axis + 1) % 3];
        const double last = opposite[(axis + 2) % 3];
        const double slope = opposite[axis] * (other + last) - other * last;
        result.derivative[axis] = scale * damping *
                                  (angular * (slope - numerator / edges[axis]) / product +
                                   angle * ((P::alpha / 6) * (1 - damping) - 1.5) / edges[axis]);
    }
    return result;
}

/// @brief ATM term for images whose radii are known before their separations.
/// @param first Squared edge ij [Bohr²].
/// @param second Squared edge ik [Bohr²].
/// @param third Squared edge jk [Bohr²].
/// @param radius_product R0_ij R0_ik R0_jk [Bohr³].
/// @return Energy per unit C9 and its derivatives in the three squared edges.
ATV_D3_HD inline Term triangle(double first, double second, double third, double radius_product)
{
    using P = AtmDamping;
    const double product = first * second * third;
    // ratio = (s_r,3 R̄0/r̄)⁶; power = ratio^(α/6).
    const double ratio = cube(P::radius_scale * P::radius_scale) * radius_product * radius_product / product;
    static_assert(P::alpha == 16, "power below is ratio^(8/3)");
    const double power = ratio * ratio * std::cbrt(ratio * ratio);
    return triangle_with_power(first, second, third, power);
}

} // namespace ATV::pw::internal::d3
#undef ATV_D3_HD
