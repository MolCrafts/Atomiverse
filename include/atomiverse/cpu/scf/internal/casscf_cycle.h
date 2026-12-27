/// @file cpu/scf/internal/casscf_cycle.h
/// @brief One closed-shell CASSCF macro iteration. Not a public type.
///
/// The product loop is `cpu::scf::CASSCF` (`Driver<mc::Phase>`). This type
/// is the engine that loop calls. The step order is PySCF
/// `pyscf/mcscf/mc1step.py` `kernel`: `rotate_mo`, then `casci`, then the
/// orbital gradient `gen_g_hop` packs from the generalized Fock. The
/// rotation generator is diagonal Newton for standalone CASSCF and BFGS
/// for the tightly stationary SC-NEVPT2 reference.
///
/// Nothing here sets a converged flag.
#pragma once

#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/internal/casscf_pack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Orbital state for one closed-shell CASSCF macro cycle.
///
/// Construction validates the active space and copies the reference MO
/// coefficients. Each later call is one stage. This type does not decide
/// convergence.
struct CasscfCycle {
    /// @brief Validate the active space and copy the reference orbitals.
    /// @param view Integral view with dense ERIs unless packed is supplied.
    /// @param det Converged closed-shell determinant.
    /// @param e_scf_ha SCF total energy [Hartree], stored for `e_corr`.
    /// @param ncas_in Active spatial orbitals (dimensionless).
    /// @param nelecas_in Active electrons (even, closed-shell).
    /// @param packed Optional (a,b,triangular cd) ERIs [Ha] borrowed for the cycle.
    /// @throws std::invalid_argument on open-shell, missing ERI, or an
    ///         active space that does not fit the reference.
    CasscfCycle(const internal::IntegralView& view,
                const SlaterDeterminant& det, double e_scf_ha, int ncas_in,
                int nelecas_in, std::span<const double> packed = {});

    /// @brief Apply the orbital step stored by the previous `gradient`.
    ///        The first call is the identity (`rotate_mo` with u = 1).
    void rotate();

    /// @brief Active-space CI at the current orbitals (`CASSCF.casci`).
    ///        Caches `e_cas` [Hartree].
    void casci();

    /// @brief Generalized-Fock orbital gradient (`gen_g_hop`). Stores the
    ///        orbital step for the next `rotate`. Sets `gmax`.
    void gradient();

    /// @brief max |g_pq| from the last `gradient` [Hartree].
    /// @return Orbital-gradient residual. A large sentinel before the
    ///         first gradient, so a missed stage does not look converged.
    double residual() const { return gmax; }

    internal::IntegralView ints;
    xt::xtensor<double, 2> C;
    xt::xtensor<double, 2> K;
    xt::xtensor<double, 2> h_mo;
    xt::xtensor<double, 4>
        g_mo; ///< (pk|ij), k,i,j in core or active during CASCI.
    // Sized once for the four AO-to-MO contractions.
    std::span<const double> packed_eri;
    std::vector<double> first, second, third;
    // Restore the symmetric AO pair in each contiguous triangular row.
    void unpack_pairs(const double* source, double* dest,
                      std::size_t rows) const;
    xt::xtensor<double, 4> ijkp;
    xt::xtensor<double, 2> h_eff;
    xt::xtensor<double, 4> g_act;
    std::optional<internal::CasscfBfgs> bfgs;
    internal::DenseCiWorkspace ci;
    xt::xtensor<double, 2> density, fock;
    xt::xtensor<double, 4> active_pair_density, pair_density;
    xt::xtensor<double, 2>
        active_density; ///< Spin-summed active 1-RDM from gradient().
    std::vector<std::pair<int, int>> pairs;
    std::vector<double>
        grad; ///< Negative orbital derivatives in pair order [Ha].
    /// @brief SCF total stored at construction [Hartree].
    double e_scf = 0.0;
    /// @brief Last active-space CI energy [Hartree].
    double e_cas = 0.0;
    /// @brief max |g_pq| [Hartree]. Sentinel until `gradient` runs.
    double gmax = 1.0;
    int ncas = 0;
    int nelecas = 0;
    int ncore = 0;
    int n_mo = 0;
    int n_act = 0;
    bool have_step = false;
};

} // namespace scf
} // namespace cpu
} // namespace ATV
