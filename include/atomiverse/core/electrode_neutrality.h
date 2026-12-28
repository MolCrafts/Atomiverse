/// @file core/electrode_neutrality.h
/// @brief Charge constraint of the constant-potential electrode solvers.
#pragma once

namespace ATV::md
{

/// @brief What the total charge of fixed-potential electrodes is projected on.
///        Prescribed group charges take precedence over it.
enum class ElectrodeNeutrality
{
    None,       ///< The total charge follows from the potentials alone.
    Electrodes, ///< The electrode charges sum to zero.
    System,     ///< The electrode charges cancel the charge of all other atoms.
};

} // namespace ATV::md
