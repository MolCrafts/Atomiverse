/// @file src/cpu/semiempirical/dftb2_mio_populations.cpp
/// @brief Atomic and shell populations, charge residuals and atomic shifts for mio DFTB2.
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::dftb2::SccResult;

namespace
{
void sum_shells(const std::vector<int>& offsets, const std::vector<double>& values, std::vector<double>& totals)
{
    totals.assign(offsets.size() - 1, 0.);
    for (std::size_t a = 0; a < totals.size(); ++a)
    {
        for (int i = offsets[a]; i < offsets[a + 1]; ++i)
            totals[a] += values[i];
    }
}
} // namespace

const double* DFTB2::Workspace::mio_atomic_shift(const std::vector<double>& dq, const double* probe_shift)
{
    // GBSA and +U are mutually exclusive. Both shift every shell on an atom equally.
    if (!solvent)
        return probe_shift;
    if (owner->shell_resolved_scc_)
        sum_shells(charge_offsets, dq, solvent_dq);
    const auto& atomic_dq = owner->shell_resolved_scc_ ? solvent_dq : dq;
    for (int a = 0; a < gamma_atoms; ++a)
        dV[a] = reaction.potential(atomic_dq, a);
    return dV.data();
}

double DFTB2::Workspace::charge_residual(const internal::GammaLattice& gam,
                                         const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                                         const std::vector<double>& dq, std::vector<double>& output,
                                         bool unrestricted) const
{
    double error = 0.;
    for (int a = 0; a < static_cast<int>(el.size()); ++a)
    {
        const int first = gam.first_site(a);
        const int end = gam.first_site(a + 1);
        for (int site = first; site < end; ++site)
        {
            const int begin = ao0[a] + (site - first);
            const int limit = site + 1 == end ? ao0[a + 1] : begin + 1;
            double alpha = 0.;
            double beta = 0.;
            for (int i = begin; i < limit; ++i)
            {
                alpha += ps_diag[i];
                if (unrestricted)
                    beta += ps_diag_beta[i];
            }
            output[site] = alpha + beta - (owner->shell_resolved_scc_ ? reference[site] : el[a]->n_val);
            error = std::max(error, std::abs(output[site] - dq[site]));
        }
    }
    return error;
}

double DFTB2::Workspace::spin_residual(const std::vector<int>& ao0, const std::vector<double>& mspin,
                                       std::vector<double>& output) const
{
    std::ranges::fill(output, 0.0);
    for (int a = 0; a < static_cast<int>(ao0.size()) - 1; ++a)
    {
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
            output[shells ? shells->ao_shell[i] : a] += ps_diag[i] - ps_diag_beta[i];
    }
    double error = 0.;
    for (std::size_t i = 0; i < mspin.size(); ++i)
        error = std::max(error, std::abs(output[i] - mspin[i]));
    return error;
}

void DFTB2::Workspace::store_mio_populations(const SccResult& res, bool displaced, std::vector<double>& out_dq,
                                             std::vector<double>& out_spin)
{
    if (owner->shell_resolved_scc_)
    {
        sum_shells(charge_offsets, res.dq, out_dq);
        if (!displaced)
        {
            shell_dq = res.dq;
            auto& populations = owner->last_shell_populations_;
            populations.resize(shell_dq.size());
            for (std::size_t i = 0; i < shell_dq.size(); ++i)
                populations[i] = shell_dq[i] + reference[i];
        }
    }
    else
    {
        out_dq = res.dq;
    }
    if (!shells)
    {
        out_spin = res.spin;
    }
    else if (!displaced)
    {
        // Displaced +U probes need only charges. Sum the accepted shell
        // populations directly into the atomic output reserved at setup.
        sum_shells(shells->offset, shell_in, out_spin);
    }
}

} // namespace ATV::cpu::semiempirical
