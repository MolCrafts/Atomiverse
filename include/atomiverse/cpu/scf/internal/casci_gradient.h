#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/casscf_gradient.h"

namespace ATV::cpu::scf
{
class SlaterDeterminant;
namespace internal
{
class ExactJK;

/// Four equivalent centres of Tr[R G'(H)] for one ordered ket. Only
/// cross terms enter because the adjoint is linear in the perturbation.
inline double casci_weight(const CasResponse& response, int p, int q, int r, int s)
{
    const auto& h = response.reference;
    const auto& z = response.relaxed_change;
    return 2 * (h(p, q) * z(r, s) + z(p, q) * h(r, s)) - h(p, r) * z(q, s) - z(p, r) * h(q, s);
}

/// @brief Eliminate same-occupation, cross-space rotations from I [Ha].
xt::xtensor<double, 2> casci_rotations(xt::xtensor<double, 2>& I, const RealVector& eps, int core, int occ, int end);

/// @brief Total derivative of the ground root on canonical RHF orbitals.
GradientResult casci_gradient(CasscfCycle& c, const SlaterDeterminant& det, const ExactJK& jk);
} // namespace internal
} // namespace ATV::cpu::scf
