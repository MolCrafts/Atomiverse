/// @file cpu/scf/fci.cpp
/// @brief Determinant-basis full-CI solver for small systems (see fci.h). The determinant strings and
///        the Slater-Condon matrix elements (with Jordan-Wigner phases) are in
///        internal/ci_engine.h; this file assembles the dense CI matrix and diagonalizes it.
///
/// Combinatorics sanity check (by hand):
///   H2 / STO-3G: n_mo = 2, n_alpha = n_beta = 1
///                N_det = C(2,1) * C(2,1) = 2 * 2 = 4 determinants.
///   He / STO-3G: n_mo = 1, n_alpha = n_beta = 1
///                N_det = C(1,1) * C(1,1) = 1 * 1 = 1 determinant
///                => single determinant => FCI == RHF => e_corr == 0 exactly.

#include "atomiverse/cpu/scf/fci.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/scf/casci.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casci_pack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/fci_pack.h"
#include "atomiverse/cpu/scf/internal/fitted_casci.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf
{

namespace
{
using Spin = SlaterDeterminant::Spin;

long long fci_dimension(const internal::IntegralView& ints, const SlaterDeterminant& det, int n_states)
{
    if (ints.ERI.size() == 0)
        throw std::invalid_argument("FCI requires materialized ERIs (compute_eri=true)");
    if (!det.restricted() || det.generalized() || det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
        throw std::invalid_argument("FCI requires a closed-shell RHF reference");
    return ci_dimension(static_cast<int>(det.coefficients(Spin::alpha).shape(1)), det.n_electrons(Spin::alpha),
                        det.n_electrons(Spin::beta), n_states);
}
} // namespace

FCIResult fci_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha, int n_states)
{
    const auto n_det = fci_dimension(ints, det, n_states);
    const xt::xtensor<double, 2> C = det.coefficients(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);

    // Full MO integrals (chemists' notation); the shared engine builds the dense
    // CI matrix from ci_element and diagonalizes it.
    const xt::xtensor<double, 2> h = mo_hcore(ints.Hcore, C, n_mo);
    const xt::xtensor<double, 4> g = ao2mo_full(ints.ERI, C, n_mo);
    CiDiagnostics state{};
    internal::CiRoots roots;
    const CiSolution sol = internal::dense_ci_solve(h, g, ints.V_nuc, n_alpha, n_alpha, &state, &roots, n_states);
    auto result = state.checked_fci_result("FCI", n_mo, n_det, n_alpha, sol.energy, e_scf_ha);
    roots.energies.front() = result.e_fci;
    result.root_energies = std::move(roots.energies);
    result.multiplicities = std::move(roots.multiplicities);
    return result;
}

FCIResult CiDiagnostics::checked_fci_result(const char* label, int orbitals, long long dimension, int occupied,
                                            double energy, double reference) const
{
    ATV_INFO_CAT("scf",
                 "{} M={} D={} sector=({},{}) traces=({:.16g},{:.16g}) "
                 "residual={:.16g} Ha",
                 label, orbitals, dimension, occupied, occupied, alpha, beta, residual);
    const double correlation = energy - reference;
    if (!(std::isfinite(correlation) && residual <= 1e-10 && std::abs(alpha - occupied) <= 1e-10 &&
          std::abs(beta - occupied) <= 1e-10))
        throw std::runtime_error(std::string(label) + ": invalid ground state");
    // A scalar Hamiltonian has zero residual even for a wrong reference.
    if (dimension == 1)
    {
        if (std::abs(correlation) > 1e-10)
            throw std::runtime_error(std::string(label) + ": single determinant differs from RHF");
        return {reference, 0.0};
    }
    return {energy, correlation};
}

namespace
{
internal::CasciIntegrals exact_casci(const internal::IntegralView& ints, const SlaterDeterminant& det,
                                     const xt::xtensor<double, 2>& C, int ncore, int ncas,
                                     const internal::ExactJK* cached_jk)
{
    if (ints.ERI.size() == 0 && (!cached_jk || !cached_jk->coulomb_cache_screening_bound()))
    {
        throw std::invalid_argument("casci_energy: ERI is not materialized; "
                                    "call with compute_eri=true.");
    }
    // Eliminate the frozen core in the AO basis. For D = C_core C_core^T,
    // F = h + 2J[D] - K[D], E_core = V_nuc + Tr[D(h+F)]. This takes one
    // O(N_AO^4) contraction and transforms only active four-index integrals,
    // avoiding an O((ncore+ncas)^4) MO tensor for a small active window.
    double e_core = ints.V_nuc;
    auto inactive = ints.Hcore;
    if (ncore > 0)
    {
        const int n = static_cast<int>(C.shape(0));
        const auto density = linalg::build_density_matrix(det.coefficients(Spin::alpha), ncore, n);
        if (ints.ERI.size() == 0)
        {
            RealMatrix coulomb;
            RealMatrix exchange;
            cached_jk->compute(density, coulomb, exchange);
            inactive += 2.0 * coulomb - exchange;
        }
        else
        {
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    for (int k = 0; k < n; ++k)
                    {
                        for (int l = 0; l < n; ++l)
                            inactive(i, j) += density(k, l) * (2.0 * ints.ERI(i, j, k, l) - ints.ERI(i, k, j, l));
                    }
                }
            }
        }
        e_core += xt::sum(density * (ints.Hcore + inactive))();
    }
    const xt::xtensor<double, 2> active = xt::view(C, xt::all(), xt::range(ncore, ncore + ncas));
    auto h_eff = mo_hcore(inactive, active, ncas);
    auto g_act = ints.ERI.size() != 0 ? ao2mo_full(ints.ERI, active, ncas) : ao2mo_full(*cached_jk, active);
    return {e_core, std::move(h_eff), std::move(g_act)};
}
} // namespace

CASCIResult casci_energy(const internal::IntegralView& ints, const SlaterDeterminant& det, double e_scf_ha, int ncas,
                         int nelecas, internal::CasciSource source, int n_states)
{
    if (det.n_electrons(Spin::alpha) != det.n_electrons(Spin::beta))
    {
        throw std::invalid_argument("casci_energy: closed-shell reference only (n_alpha must equal "
                                    "n_beta).");
    }
    if (ncas <= 0)
    {
        throw std::invalid_argument("casci_energy: ncas must be positive (got " + std::to_string(ncas) + ")");
    }
    if (nelecas < 0 || (nelecas % 2) != 0)
    {
        throw std::invalid_argument("casci_energy: closed-shell CAS requires even nelecas (got " +
                                    std::to_string(nelecas) + ")");
    }

    const xt::xtensor<double, 2> C = det.coefficients(Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_alpha = det.n_electrons(Spin::alpha);
    const int n_act_a = nelecas / 2;
    const int n_act_b = n_act_a;
    const int ncore = n_alpha - n_act_a;

    if (n_act_a > ncas)
    {
        throw std::invalid_argument("casci_energy: nelecas/2=" + std::to_string(n_act_a) +
                                    " exceeds ncas=" + std::to_string(ncas));
    }
    if (ncore < 0)
    {
        throw std::invalid_argument("casci_energy: ncore=" + std::to_string(ncore) +
                                    " is negative (nelecas too large for the reference occupation)");
    }
    if (ncas > n_mo - ncore)
    {
        throw std::invalid_argument("casci_energy: ncore+ncas=" + std::to_string(static_cast<long long>(ncore) + ncas) +
                                    " exceeds n_mo=" + std::to_string(n_mo));
    }

    ci_dimension(ncas, n_act_a, n_act_b, n_states);
    const auto* fit = std::get_if<std::reference_wrapper<const RealMatrix>>(&source);
    const auto [e_core, h_eff, g_act] =
        fit ? internal::fitted_casci(ints, C, ncore, ncas, fit->get())
            : exact_casci(ints, det, C, ncore, ncas, std::get<const internal::ExactJK*>(source));

    internal::CiRoots roots;
    const double energy =
        internal::dense_ci_solve(h_eff, g_act, e_core, n_act_a, n_act_b, nullptr, &roots, n_states).energy;
    return {energy,
            energy - e_scf_ha,
            ncas,
            nelecas,
            ncore,
            energy - e_core,
            std::move(roots.energies),
            std::move(roots.multiplicities)};
}

} // namespace ATV::cpu::scf
