#pragma once
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{
/// @brief Restricted CCSD densities at fixed orbitals, including frozen electrons.
struct CCSDDensityResult
{
    double e_tot = 0;            ///< Total energy [Hartree].
    double e_corr = 0;           ///< Correlation energy [Hartree].
    double t_residual = 0;       ///< Packed norm of the final unmixed T increment.
    double lambda_residual = 0;  ///< Packed norm of the final unmixed Lambda increment.
    xt::xtensor<double, 2> rdm1; ///< Spin sum D(p,q) in the working AO basis [dimensionless].
    xt::xtensor<double, 4> rdm2; ///< Spin sum Gamma(p,q,r,s) in chemist AO order [dimensionless].
};
} // namespace ATV::cpu::scf
