#pragma once
#include "atomiverse/cpu/scf/ccsd_density.h"
#include "atomiverse/cpu/scf/internal/restricted_gradient.h"

namespace ATV::cpu::scf::internal
{
/// Derivatives of the triples correction at fixed canonical orbitals.
/// Amplitude derivatives are in Ha before spin projection. Fock and
/// integral derivatives use the ordered (unsymmetrized) MO indices.
struct TriplesResponse
{
    xt::xtensor<double, 2> singles, fock;
    xt::xtensor<double, 4> doubles, integral;
};

GradientResult ccsd_t_gradient(const Frame& frame, const IntegralView& pack, const SlaterDeterminant& det,
                               CCSDDensityResult density, const TriplesResponse& response, double total_ha);
} // namespace ATV::cpu::scf::internal
