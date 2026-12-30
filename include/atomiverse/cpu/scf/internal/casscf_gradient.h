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
/// @brief Check the normalized CI eigenpair and form every generalized Fock column.
void complete_cas_fock(CasscfCycle& c);

struct CasResponse
{
    xt::xtensor<double, 2> reference;
    xt::xtensor<double, 2> relaxed_change;
};

/// @brief Contract integral derivatives at fixed densities, optionally with RHF response.
GradientResult contract_cas_gradient(const CasscfCycle& c, const xt::xtensor<double, 2>& D,
                                     const xt::xtensor<double, 2>& W, const CasResponse* response);

/// @brief Analytic gradient of a converged cycle.
/// @param D Total density.
GradientResult casscf_gradient(CasscfCycle& c, const xt::xtensor<double, 2>& D);
} // namespace internal
} // namespace ATV::cpu::scf
