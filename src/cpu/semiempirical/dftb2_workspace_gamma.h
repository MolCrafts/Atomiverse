/// @file src/cpu/semiempirical/dftb2_workspace_gamma.h
/// @brief Size the Gamma-point matrices and mixing buffers.
#pragma once

#include "dftb2_workspace_state.h"

#include <cstddef>
#include <memory>

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::prepare_gamma(int n_at, int n_ao, bool unrestricted)
{
    const std::size_t spins = unrestricted ? (shells ? shells->shift.size() : n_at) : 0;
    const auto charges = owner->shell_resolved_scc_ ? reference.size() : static_cast<std::size_t>(n_at);
    const bool same = mix_in.size() == charges + spins && eigen && gamma_atoms == n_at &&
                      H0.shape(0) == static_cast<std::size_t>(n_ao) && (eps_beta.size() != 0) == unrestricted;
    if (same)
        return;
    // Publish the identity last so an allocation failure is retryable.
    gamma_atoms = 0;
    eigen = std::make_unique<internal::FactoredOrbitals>(n_ao);
    const auto nao = static_cast<std::size_t>(n_ao);
    eps.resize({nao});
    eps_beta.resize({unrestricted ? nao : 0});
    for (auto* matrix : {&H0, &S, &H, &P})
        matrix->resize({nao, nao});
    if (unrestricted)
    {
        Hb.resize({nao, nao});
        Pb.resize({nao, nao});
    }
    ps_diag.resize(nao);
    ps_diag_beta.resize(unrestricted ? nao : 0);
    if (owner->sk_set_ != DftbSkSet::MioSketch)
        dV.resize(n_at);
    shift_a.resize(nao);
    shift_b.resize(unrestricted ? nao : 0);
    mix_in.resize(charges + spins);
    mix_out.resize(mix_in.size());
    gamma_atoms = n_at;
}

} // namespace ATV::cpu::semiempirical
