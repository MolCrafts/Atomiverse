#pragma once
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <optional>

namespace ATV::cpu::scf::internal
{
/// Extract chemist MO blocks with virtual indices 0..nvir-1.
struct MoBlocks
{
    xt::xtensor<double, 4> oovv;     // (ij|ab)
    xt::xtensor<double, 4> ovvo;     // (ia|bj)
    xt::xtensor<double, 4> ovoo;     // (ia|jk)
    xt::xtensor<double, 4> ovvv;     // (ia|bc)
    xt::xtensor<double, 4> oooo;     // [IJ,ij] = (Ii|Jj)
    xt::xtensor<double, 4> vvvv;     // [ab,CD] = (aC|bD)
    xt::xtensor<double, 2> direct;   // [JD,ia] = (JD|ai)
    xt::xtensor<double, 2> exchange; // [JD,ia] = (iJ|Da)
};

/// Bound the transformed ERI error [Ha] and refine the borrowed bare Coulomb cache
/// if needed. A null cache on return requires a dense transform.
double adc_cache_error(const IntegralView& ints, const SlaterDeterminant& det, const ExactJK*& cache,
                       std::optional<ExactJK>& refined);
} // namespace ATV::cpu::scf::internal
