#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/lj_type_table.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_LJ_SWITCH_HD __host__ __device__
#else
#define ATV_LJ_SWITCH_HD
#endif

namespace ATV::internal
{

/// Potential switch of one LJ pair: U(r) is multiplied by
/// S(x) = 1 − 10x³ + 15x⁴ − 6x⁵ with x = (r − r₁)/(r_c − r₁) between the switch
/// radius r₁ and the pair cutoff r_c. S and its first two derivatives are
/// continuous at both ends. One formula for both backends.
///
/// @param r Separation [Å], above r₁.
/// @param inverse_r 1/r [1/Å]. Every caller already has it or a cheaper form of it.
/// @param inner r₁ [Å].
/// @param inverse_width 1/(r_c − r₁) [1/Å].
/// @param energy LJ energy without an offset [eV]; switched on return.
/// @param fpair −(dU/dr)/r [eV/Å²]; switched on return.
template <typename T>
ATV_LJ_SWITCH_HD inline void switch_lj_potential(T r, T inverse_r, T inner, T inverse_width, T& energy, T& fpair)
{
    const T x = (r - inner) * inverse_width;
    const T s = T(1) + x * x * x * (T(-10) + x * (T(15) - T(6) * x));
    const T ds = T(-30) * x * x * (T(1) - x) * (T(1) - x) * inverse_width;
    fpair = s * fpair - energy * ds * inverse_r;
    energy *= s;
}

/// 1/(r_c − r₁) of a resolved type pair; 0 without an LJ site.
/// @throws std::invalid_argument unless r₁ lies below an active cutoff.
inline double lj_switch_inverse_width(const LJPairCoeff& row, double inner)
{
    if (row.epsilon == 0 || row.cut_lj <= 0)
        return 0;
    if (!(row.cut_lj > inner))
        throw std::invalid_argument("PairLJCutCoulLong: potential-switch radius must lie below every active LJ cutoff");
    return 1 / (row.cut_lj - inner);
}

/// The radius of a switch, or 0 for none.
/// @throws std::invalid_argument for a negative or non-finite radius.
inline double checked_lj_potential_switch(double inner)
{
    if (!std::isfinite(inner) || inner < 0)
        throw std::invalid_argument("PairLJCutCoulLong: potential-switch radius must be finite and >= 0");
    return inner;
}

} // namespace ATV::internal

#undef ATV_LJ_SWITCH_HD
