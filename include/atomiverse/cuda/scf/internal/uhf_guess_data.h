/// @file cuda/scf/internal/uhf_guess_data.h
/// @brief Geometry-independent MINAO constants packed from the shared tables.
#pragma once

#include <vector>

namespace ATV::cuda::scf::internal {

/// Empty for unsupported elements. UHF then starts from Hcore.
struct UhfMinaoData {
    // Device auxiliary coverage is independent of the target STO-3G table.
    static constexpr bool supports(int z) { return z >= 1 && z <= 9; }

    UhfMinaoData(const int* atomic_numbers, int natm);
    std::vector<double> alpha, coefficient, occupation;
    std::vector<int> primitive_offset{0}, angular, atom, ao_shell, ao_cart;
};

} // namespace ATV::cuda::scf::internal
