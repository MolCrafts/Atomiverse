#pragma once
#include "atomiverse/potentials/internal/gb_obc2.h"

namespace ATV::cpu::internal
{
// Nguyen, Roe & Simmerling, JCTC 9 (2013) 2020–2034. The volume term
// uses step(0) = 1. For a negative screen at U = a, L = r - b > a,
// so the lower bound is inactive even though the integral is nonzero.
template <bool derivative>
inline double gbn2_screen(double offset, double scaled, double r)
{
    if (scaled < 0 && offset == r + scaled)
        offset = 0;
    return potentials::internal::obc_screen<derivative, true>(offset, scaled, r);
}
} // namespace ATV::cpu::internal
