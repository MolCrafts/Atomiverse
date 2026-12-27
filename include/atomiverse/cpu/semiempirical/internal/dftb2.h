#pragma once

#include <vector>

#include "atomiverse/cpu/semiempirical/td_dftb2.h"

namespace ATV::cpu::semiempirical::internal {

/// Lowest eigenpairs of an assembled TD-DFTB response matrix.
struct CasidaRoots {
    /// The caller has checked 1 <= n_states <= response.n_pair.
    CasidaRoots(const TdDftbResult& response, int n_states);

    std::vector<double> lambda;  // squared excitation energies [eV²]
    std::vector<double> vectors; // one contiguous vector per singlet root
};

} // namespace ATV::cpu::semiempirical::internal
