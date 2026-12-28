/// @file cpu/scf/internal/ccsd_pack.h
/// @brief Private spin-orbital amplitude pack of the EOM-EE and EOM-SF solves.
#pragma once

#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/ccsd.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Converged spin-orbital CCSD amplitudes and antisymmetrized MO blocks
///        shared by EOM-EE, EOM-CC2 and EOM-SF (private).
struct CCSDSolution {
    CCSDResult result;
    /// Spin-orbital T₁ [no, nv] and T₂ [no, no, nv, nv] (physicist ⟨⟩).
    xt::xtensor<double, 2> t1;
    xt::xtensor<double, 4> t2;
    /// Antisymmetrized spin-orbital ERI blocks ⟨pq||rs⟩.
    xt::xtensor<double, 4> oooo;
    xt::xtensor<double, 4> ooov;
    xt::xtensor<double, 4> oovv;
    xt::xtensor<double, 4> ovov;
    xt::xtensor<double, 4> ovvv;
    xt::xtensor<double, 4> vvvv;
    /// Canonical Fock blocks (diagonal ε in spin-orbital basis).
    xt::xtensor<double, 2> foo;
    xt::xtensor<double, 2> fvv;
    xt::xtensor<double, 2> fov;
    /// Spin-orbital orbital energies [no+nv].
    std::vector<double> eps_so;
    int no = 0;       ///< Occupied spin-orbitals.
    int nv = 0;       ///< Virtual spin-orbitals.
    int n_occ_sp = 0; ///< Occupied spatial MOs (closed-shell: n_α = n_β).
    int n_vir_sp = 0; ///< Virtual spatial MOs (closed-shell).
    /// Open-shell (UHF) channel sizes for EOM-SF root selection. Layout of
    /// spin-orbitals: occ = [α₀…α_{nα−1} | β₀…β_{nβ−1}],
    /// vir = [α₀…α_{nva−1} | β₀…β_{nvb−1}]. For closed-shell RHF these match
    /// `n_occ_sp` / `n_vir_sp` on both spins.
    int n_alpha = 0;
    int n_beta = 0;
    int n_vir_a = 0;
    int n_vir_b = 0;
};

/// @brief Spin-orbital form of converged closed-shell amplitudes for EOM-EE.
/// @param cycle All-electron spatial CCSD or CC2 amplitudes and MO integrals.
/// @param eps Orbital energies of the reference [Hartree].
/// @param ground Energies of the converged amplitudes [Hartree].
/// @return Amplitudes, Fock blocks and ⟨pq||rs⟩ blocks, α before β. Without
///         virtual orbitals only the sizes and `ground` are set.
CCSDSolution spin_orbital_solution(const CcsdSpatialCycle& cycle,
                                   const xt::xtensor<double, 1>& eps,
                                   const CCSDResult& ground);

} // namespace scf
} // namespace cpu
} // namespace ATV
