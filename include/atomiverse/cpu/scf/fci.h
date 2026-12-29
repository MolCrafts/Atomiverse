/// @file cpu/scf/fci.h
/// @brief Tiny full CI (public API) — use `FCI<RHF>{rhf}.calc_energy(frame)`.
#pragma once

#include <vector>

namespace ATV::cpu::scf
{

/// @brief Exact full-CI energies and spin multiplicities on an RHF reference.
struct FCIResult
{
    double e_fci;  ///< Exact (full-CI) total energy [Hartree].
    double e_corr; ///< Correlation energy e_fci - scf.energy [Hartree] (<= 0).
    /// @brief Lowest fixed-orbital total energies [Hartree], including the ground state.
    std::vector<double> root_energies{};
    /// @brief Spin multiplicities 2S+1 in root order (dimensionless).
    std::vector<int> multiplicities{};
};

// Pack-based entry is private — see internal/fci_pack.h. Public: FCI<RHF> (post_hf.h).

} // namespace ATV::cpu::scf
