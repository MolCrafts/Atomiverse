/// @file cpu/multiscale/internal/remap_energy.h
/// @brief Energy inputs to an instantaneous change of resolution.
#pragma once

namespace ATV::cpu::multiscale::internal
{

/// @brief Treatment of the isolated reference forces after projection.
enum class Preload
{
    Linear,   ///< Fixed reference forces.
    Objective ///< Include the quadratic correction from reference bonds.
};

/// @brief Keep all four potentials for the roundoff bound, in eV.
struct RemapPotential
{
    double original{};             ///< All atoms before projection.
    double mapped{};               ///< All atoms with the replaced sites reconstructed.
    double lower{};                ///< Reconstructed sites in isolation.
    double reference{};            ///< The same isolated sites in the reference configuration.
    double preload_work{};         ///< Isolated reference forces dotted with site displacements.
    double geometric{};            ///< Signed quadratic preload energy, subtracted from heat once [eV].
    Preload rule{Preload::Linear}; ///< Rule used to compute the preload terms.
};

/// @brief The retained atoms keep their velocities and cancel from the kinetic balance.
struct RemapEnergy
{
    RemapPotential potential; ///< Potential energies and preload work [eV].
    double atom_kinetic{};    ///< Kinetic energy of the replaced atoms [eV].
    double node_kinetic{};    ///< Kinetic energy of the fitted nodes [eV].
};

} // namespace ATV::cpu::multiscale::internal
