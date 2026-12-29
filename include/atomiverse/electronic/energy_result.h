/// @file electronic/energy_result.h
/// @brief What `calc_energy` of every electronic-structure method returns.
#pragma once

namespace ATV::electronic
{

/// @brief Total energy and convergence record of one evaluation.
///
/// `calc_energy(frame)` of a Gaussian SCF or DFTB/xTB method returns it as it is;
/// plane-wave, GPW and NDDO results derive from it and add their own terms.
struct EnergyResult
{
    /// @brief Total energy [Hartree], the value that `calc_energy(Frame&)` writes to
    ///        `kEnergy`: dispersion included, free energy \(F\) with smeared occupations.
    double energy_ha = 0;
    bool converged = false; ///< Whether the self-consistency loop met its thresholds.
    int iterations = 0;     ///< Self-consistency iterations; 0 for a method without a loop.
};

} // namespace ATV::electronic
