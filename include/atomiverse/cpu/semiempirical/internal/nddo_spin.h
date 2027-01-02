/// @file cpu/semiempirical/internal/nddo_spin.h
/// @brief Unrestricted spin diagnostics in the orthonormal NDDO basis.
#pragma once

#include <span>

#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"
#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cpu::semiempirical::internal
{

/// @brief Publish atomic spin populations [e] and the UHF expectation of S² [ℏ²].
/// The squared overlap of the occupied spaces is Tr(P_alpha P_beta).
/// Each off-diagonal element occurs twice in the trace but once in packed storage.
inline void nddo_spin(const NDDOSystem& system, std::span<const double> alpha, std::span<const double> beta,
                      ATV::semiempirical::NDDOResult& result)
{
    result.n_alpha = system.n_alpha;
    result.n_beta = system.n_beta;
    result.spin_populations.resize(system.atoms.size());
    double overlap = 0.0;
    for (std::size_t a = 0; a < system.atoms.size(); ++a)
    {
        const auto& atom = system.atoms[a];
        double population = 0.0;
        for (int i = atom.first_ao; i <= atom.last_ao; ++i)
        {
            const auto diagonal = packed_index(i, i);
            population += alpha[diagonal] - beta[diagonal];
            double lower = 0.0;
            for (auto k = packed_index(i, 0); k < diagonal; ++k)
                lower += alpha[k] * beta[k];
            overlap += alpha[diagonal] * beta[diagonal] + 2 * lower;
        }
        result.spin_populations[a] = population;
    }
    const double sz = 0.5 * (system.n_alpha - system.n_beta);
    result.spin_squared = sz * (sz + 1) + (system.n_beta - overlap);
}

} // namespace ATV::cpu::semiempirical::internal
