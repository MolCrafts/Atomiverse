/// @file cpu/scf/internal/fitted_casci.h
/// @brief Frozen-core and active-space integrals for fixed-orbital CI.
#pragma once

#include "atomiverse/cpu/scf/internal/integral_view.h"

namespace ATV::cpu::scf::internal
{

struct CasciIntegrals
{
    double core;
    xt::xtensor<double, 2> h;
    xt::xtensor<double, 4> g;
};

/// Project whitened Cartesian AO pair columns onto a validated core and active window.
CasciIntegrals fitted_casci(const IntegralView& ints, const xt::xtensor<double, 2>& coefficients, int core, int active,
                            const RealMatrix& pairs);

} // namespace ATV::cpu::scf::internal
