#pragma once
#include "atomiverse/cpu/scf/gradient_result.h"
namespace ATV::cpu::scf
{
struct CasscfCycle;
namespace internal
{
/// First-centre derivative coefficient for one ordered ket, including
/// core, mixed and correlated active contributions (chemist ordering).
/// @param P Core density.
/// @param D Total density.
double casscf_weight(const xt::xtensor<double, 2>& P, const xt::xtensor<double, 2>& D, int p, int q, int r, int s,
                     double active);
/// @brief Analytic gradient of a converged cycle.
/// @param D Total density.
GradientResult casscf_gradient(CasscfCycle& c, const xt::xtensor<double, 2>& D);
} // namespace internal
} // namespace ATV::cpu::scf
