#pragma once

#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{
/// @brief Energies of the positive-weight model space, including nuclear repulsion.
struct QDNEVPT2Result
{
    /// @brief CASSCF totals in selected root order [Hartree].
    std::vector<double> root_energies;
    /// @brief Symmetric effective Hamiltonian in that same basis [Hartree].
    xt::xtensor<double, 2> effective_hamiltonian;
    /// @brief Eigenvalues of the effective Hamiltonian in ascending order [Hartree].
    std::vector<double> energies;
};
} // namespace ATV::cpu::scf
