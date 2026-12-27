#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"
#include <cmath>
#include <stdexcept>
namespace ATV::path::internal {
inline double pimd_mass(const auto& masses, int nlocal) {
    if (nlocal <= 0)
        throw std::invalid_argument("Pimd: supply at least one atom");
    const double mass = masses[0];
    for (int i = 0; i < nlocal; ++i)
        if (!(mass > 0) || !std::isfinite(mass) || masses[i] != mass)
            throw std::invalid_argument(
                "Pimd: supply equal finite positive atom masses");
    return mass;
}

inline double pimd_spring(double temperature_K, int n_beads, double mass_amu,
                          const units::UnitSystem& u) {
    // ℏ = hplanck / 2π. m_eff = mvv2e * m. β = 1/(boltz T), run's units.
    const double hbar = u.planck_constant() / (2.0 * units::pi);
    const double kT = u.boltzmann_constant() * temperature_K;
    const double beta = 1.0 / kT;
    const double m_eff = u.kinetic_energy.scale() * mass_amu;
    const double beta_hbar = beta * hbar;
    return m_eff * static_cast<double>(n_beads) / (beta_hbar * beta_hbar);
}

inline void validate_pimd(int n_beads, double temperature, double dt,
                          BigInt steps_per_block, double k_external) {
    if (n_beads < 2)
        throw std::invalid_argument("Pimd: n_beads must be ≥ 2");
    if (!(temperature > 0.0) || !std::isfinite(temperature))
        throw std::invalid_argument("Pimd: temperature must be > 0");
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::invalid_argument("Pimd: dt must be > 0");
    if (steps_per_block < 1)
        throw std::invalid_argument("Pimd: steps_per_block must be ≥ 1");
    if (!(k_external >= 0.0) || !std::isfinite(k_external))
        throw std::invalid_argument("Pimd: k_external must be ≥ 0");
}

inline double free_rg2(int n_beads, double temperature, double mass_amu_,
                       const units::UnitSystem& units) {
    // 3D free ring polymer (single particle):
    // ⟨R_g²⟩ = (ℏ² β / (4 m_eff)) (1 − 1/P²), run's units.
    // Ref: Tuckerman, Statistical Mechanics; Chandler & Wolynes (1981).
    const double hbar = units.planck_constant() / (2.0 * units::pi);
    const double kT = units.boltzmann_constant() * temperature;
    const double beta = 1.0 / kT;
    const double m_eff = units.kinetic_energy.scale() * mass_amu_;
    const double P = static_cast<double>(n_beads);
    return (hbar * hbar * beta / (4.0 * m_eff)) * (1.0 - 1.0 / (P * P));
}

} // namespace ATV::path::internal
