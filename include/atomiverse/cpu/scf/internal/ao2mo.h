/// @file cpu/scf/internal/ao2mo.h
/// @brief Private AO→MO integral transforms shared across the post-HF methods.
///
/// These free functions are BLAS kernels (chemist-notation four-index / core
/// Hamiltonian transforms), reused by MP2/MP3/MP4, CCSD, CISD, ADC, GF2,
/// G0W0, BSE, CASSCF and FCI. They are private post-HF workspace: the public
/// MP2 header exposes only `MP2Result` and the `RHF/UHF/ROHF::mp2(frame)`
/// entry, never these transforms. Definitions live in `src/cpu/scf/mp2.cpp`.
#pragma once

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{

namespace internal
{
class ExactJK;
/// @brief Transform packed (row, column) AO pairs. The column pair transforms first,
/// so the output order is (first, second, left, right).
xt::xtensor<double, 4> ao2mo_packed(const xt::xtensor<double, 2>& pairs, const xt::xtensor<double, 2>& left,
                                    const xt::xtensor<double, 2>& right, const xt::xtensor<double, 2>& first,
                                    const xt::xtensor<double, 2>& second);

/// @brief Transform chemist ERIs with an independent coefficient block per index.
xt::xtensor<double, 4> ao2mo_block(const xt::xtensor<double, 4>& eri_ao, const xt::xtensor<double, 2>& C0,
                                   const xt::xtensor<double, 2>& C1, const xt::xtensor<double, 2>& C2,
                                   const xt::xtensor<double, 2>& C3);
} // namespace internal

/// @brief Transform an admitted bare or validated erf cache to (ia|pq) with independent ket blocks.
xt::xtensor<double, 4> ao2mo_cached_ov(const internal::ExactJK& cache, const xt::xtensor<double, 2>& Co,
                                       const xt::xtensor<double, 2>& Cv, const xt::xtensor<double, 2>& left,
                                       const xt::xtensor<double, 2>& right);

/// @brief Transform AO two-electron integrals to the MO (ia|jb) ovov block.
xt::xtensor<double, 4> ao2mo_ovov(const xt::xtensor<double, 4>& ERI, const xt::xtensor<double, 2>& C, int n_occ,
                                  int n_mo);

/// @brief Transform AO two-electron integrals to the full (pq|rs) MO tensor.
xt::xtensor<double, 4> ao2mo_full(const xt::xtensor<double, 4>& ERI, const xt::xtensor<double, 2>& C, int n_mo);

/// @brief Transform an admitted bare Coulomb cache in the same AO basis as C.
xt::xtensor<double, 4> ao2mo_full(const internal::ExactJK& cache, const xt::xtensor<double, 2>& C);

/// @brief Upper bound on the squared spectral norm of an MO coefficient block.
double coefficient_norm_squared(const xt::xtensor<double, 2>& C);

/// @brief Transform the AO core Hamiltonian to the MO basis.
xt::xtensor<double, 2> mo_hcore(const xt::xtensor<double, 2>& Hcore, const xt::xtensor<double, 2>& C, int n_mo);

} // namespace ATV::cpu::scf
