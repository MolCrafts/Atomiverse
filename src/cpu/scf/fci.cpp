/// @file cpu/scf/fci.cpp
/// @brief Implementation of the tiny determinant-basis full-CI solver (see
///        fci.h). The determinant bitstring enumeration and the Slater-Condon
///        Case A-D matrix elements (with Jordan-Wigner phases) now live in the
///        shared internal/ci_engine.h; this file assembles the dense CI matrix
///        via that engine and runs the dense eigh.
///
/// Combinatorics sanity check (by hand):
///   H2 / STO-3G: n_mo = 2, n_alpha = n_beta = 1
///                N_det = C(2,1) * C(2,1) = 2 * 2 = 4 determinants.
///   He / STO-3G: n_mo = 1, n_alpha = n_beta = 1
///                N_det = C(1,1) * C(1,1) = 1 * 1 = 1 determinant
///                => single determinant => FCI == RHF => e_corr == 0 exactly.

#include "atomiverse/cpu/scf/fci.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/casci.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casci_pack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/fci_pack.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV {
namespace cpu {
namespace scf {

namespace {
using Spin = SlaterDeterminant::Spin;

long long fci_dimension(const internal::IntegralView& ints,
                        const SlaterDeterminant& det) {
    if (ints.ERI.size() == 0)
        throw std::invalid_argument(
            "FCI requires materialized ERIs (compute_eri=true)");
    if (!det.restricted() || det.generalized()
        || det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
        throw std::invalid_argument(
            "FCI requires a closed-shell RHF reference");
    return ci_dimension(
        static_cast<int>(det.coefficients(Spin::alpha).shape(1)),
        det.n_electrons(Spin::alpha), det.n_electrons(Spin::beta));
}
} // namespace

xt::xtensor<double, 2> fci_hamiltonian(const internal::IntegralView& ints,
                                       const SlaterDeterminant& det) {
    fci_dimension(ints, det);
    const xt::xtensor<double, 2> C = det.coefficients(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);

    // MO-basis one- and two-electron integrals (chemists' notation).
    const xt::xtensor<double, 2> h = mo_hcore(ints.Hcore, C, n_mo);
    const xt::xtensor<double, 4> g = ao2mo_full(ints.ERI, C, n_mo);

    const std::vector<std::uint64_t> alphas = enumerate_strings(n_mo, n_alpha);
    return ci_matrix(alphas, alphas, h, g, ints.V_nuc);
}

FCIResult fci_energy(const internal::IntegralView& ints,
                     const SlaterDeterminant& det, double e_scf_ha) {
    const auto n_det = fci_dimension(ints, det);
    const xt::xtensor<double, 2> C = det.coefficients(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);

    // Full MO integrals (chemists' notation); the shared engine builds the dense
    // CI matrix from ci_element and diagonalizes it.
    const xt::xtensor<double, 2> h = mo_hcore(ints.Hcore, C, n_mo);
    const xt::xtensor<double, 4> g = ao2mo_full(ints.ERI, C, n_mo);
    CiDiagnostics state;
    const CiSolution sol =
        dense_ci_solve(h, g, ints.V_nuc, n_alpha, n_alpha, &state);
    return state.checked_fci_result("FCI", n_mo, n_det, n_alpha, sol.energy,
                                    e_scf_ha);
}

FCIResult CiDiagnostics::checked_fci_result(const char* label, int orbitals,
                                            long long dimension, int occupied,
                                            double energy,
                                            double reference) const {
    ATV_INFO_CAT("scf",
                 "{} M={} D={} sector=({},{}) traces=({:.16g},{:.16g}) "
                 "residual={:.16g} Ha",
                 label, orbitals, dimension, occupied, occupied, alpha, beta,
                 residual);
    const double correlation = energy - reference;
    if (!(std::isfinite(correlation) && residual <= 1e-10
          && std::abs(alpha - occupied) <= 1e-10
          && std::abs(beta - occupied) <= 1e-10))
        throw std::runtime_error(std::string(label) + ": invalid ground state");
    // A scalar Hamiltonian has zero residual even for a wrong reference.
    if (dimension == 1) {
        if (std::abs(correlation) > 1e-10)
            throw std::runtime_error(std::string(label)
                                     + ": single determinant differs from RHF");
        return {reference, 0.0};
    }
    return {energy, correlation};
}

CASCIResult casci_energy(const internal::IntegralView& ints,
                         const SlaterDeterminant& det, double e_scf_ha,
                         int ncas, int nelecas,
                         const internal::ExactJK* cached_jk) {
    using Spin = SlaterDeterminant::Spin;
    if (ints.ERI.size() == 0
        && (!cached_jk || !cached_jk->coulomb_cache_screening_bound())) {
        throw std::invalid_argument("casci_energy: ERI is not materialized; "
                                    "call with compute_eri=true.");
    }
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta)) {
        throw std::invalid_argument(
            "casci_energy: closed-shell reference only (n_alpha must equal "
            "n_beta).");
    }
    if (ncas <= 0) {
        throw std::invalid_argument("casci_energy: ncas must be positive (got "
                                    + std::to_string(ncas) + ")");
    }
    if (nelecas < 0 || (nelecas % 2) != 0) {
        throw std::invalid_argument(
            "casci_energy: closed-shell CAS requires even nelecas (got "
            + std::to_string(nelecas) + ")");
    }

    const xt::xtensor<double, 2> C = det.coefficients(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);
    const int n_act_a = nelecas / 2;
    const int n_act_b = n_act_a;
    const int ncore = n_alpha - n_act_a;

    if (n_act_a > ncas) {
        throw std::invalid_argument("casci_energy: nelecas/2="
                                    + std::to_string(n_act_a)
                                    + " exceeds ncas=" + std::to_string(ncas));
    }
    if (ncore < 0) {
        throw std::invalid_argument(
            "casci_energy: ncore=" + std::to_string(ncore)
            + " is negative (nelecas too large for the reference occupation)");
    }
    if (ncas > n_mo - ncore) {
        throw std::invalid_argument(
            "casci_energy: ncore+ncas="
            + std::to_string(static_cast<long long>(ncore) + ncas)
            + " exceeds n_mo=" + std::to_string(n_mo));
    }

    ci_dimension(ncas, n_act_a, n_act_b);
    // Only the core and active orbitals enter the Hamiltonian.
    const int retained = ncore + ncas;
    const auto h_full = mo_hcore(ints.Hcore, C, retained);
    const auto g_full =
        ints.ERI.size() != 0
            ? ao2mo_full(ints.ERI, C, retained)
            : ao2mo_full(*cached_jk,
                         xt::view(C, xt::all(), xt::range(0, retained)));

    // Frozen-core energy (closed-shell): E_c = Σ_i 2 h_ii + Σ_ij [2 (ii|jj) − (ij|ji)].
    double e_core = ints.V_nuc;
    for (int i = 0; i < ncore; ++i) {
        e_core += 2.0 * h_full(i, i);
        for (int j = 0; j < ncore; ++j) {
            e_core += 2.0 * g_full(i, i, j, j) - g_full(i, j, j, i);
        }
    }

    // Effective one-electron active Hamiltonian:
    // h_eff_uv = h_uv + Σ_i^core [2 (uv|ii) − (ui|iv)].
    const std::size_t na = static_cast<std::size_t>(ncas);
    xt::xtensor<double, 2> h_eff = xt::zeros<double>({na, na});
    xt::xtensor<double, 4> g_act = xt::zeros<double>({na, na, na, na});
    for (int u = 0; u < ncas; ++u) {
        const int U = ncore + u;
        for (int v = 0; v < ncas; ++v) {
            const int V = ncore + v;
            double he = h_full(U, V);
            for (int i = 0; i < ncore; ++i)
                he += 2.0 * g_full(U, V, i, i) - g_full(U, i, i, V);
            h_eff(u, v) = he;
            for (int r = 0; r < ncas; ++r) {
                const int R = ncore + r;
                for (int s = 0; s < ncas; ++s) {
                    const int S = ncore + s;
                    g_act(u, v, r, s) = g_full(U, V, R, S);
                }
            }
        }
    }

    // When ncas==n_mo and ncore==0 this is identical to full CI.
    // Active CI shift is e_core (already includes V_nuc); pass 0 as V in the
    // diagonal and fold e_core into the constant instead via v_shift=e_core.
    const double e_casci =
        dense_ci_solve(h_eff, g_act, e_core, n_act_a, n_act_b).energy;
    return CASCIResult{e_casci, e_casci - e_scf_ha, ncas, nelecas,
                       ncore,   e_casci - e_core};
}

} // namespace scf
} // namespace cpu
} // namespace ATV
