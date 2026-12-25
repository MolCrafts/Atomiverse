#pragma once
#include <array>
#include <complex>
#include <vector>

namespace ATV::scf {
/// @brief Fixed-nuclei electronic observables in atomic units.
struct RTSample {
    double time{}; ///< Time since impulse [atomic time units].
    std::array<double, 3>
        dipole{};         ///< Nuclear plus electronic dipole [e Bohr].
    double electrons{};   ///< Tr(PS) [electrons].
    double hermiticity{}; ///< Max entry of P − P†.
    double idempotency{}; ///< Max entry of D² − 2D in the orthonormal MO basis.
    std::vector<std::complex<double>>
        density; ///< Column-major AO P, empty between snapshots.
};

/// @brief Samples ordered as 0−, 0+, then each completed step. The first
/// two, each stride boundary and the final sample include the AO density.
struct RTTrajectory {
    int nao{};                     ///< Number of AO rows and columns.
    std::vector<RTSample> samples; ///< History in atomic units.
};
} // namespace ATV::scf
