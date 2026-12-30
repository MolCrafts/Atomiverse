#pragma once

#include <memory>

#include "atomiverse/cpu/observe/widom.h"

namespace ATV::cuda
{

/// @brief Standalone test-particle insertion on reduced LJ snapshots (kB = 1).
class Widom
{
  public:
    /// @brief Use a cut-and-shifted Lennard-Jones ghost interaction.
    /// @param temperature Reduced temperature.
    /// @param epsilon Well depth [energy].
    /// @param sigma LJ diameter [length].
    /// @param cutoff Truncation distance [length].
    /// @param n_trials Attempts per sample.
    /// @param seed MT19937-64 seed.
    Widom(double temperature, double epsilon, double sigma, double cutoff, int n_trials = 1000, std::uint64_t seed = 1);

    /// @brief Use hard-sphere exclusion.
    /// @param temperature Reduced temperature.
    /// @param diameter Minimum center distance [length].
    /// @param n_trials Attempts per sample.
    /// @param seed MT19937-64 seed.
    /// @param tag Must be cpu::WidomPotential::hard_sphere.
    Widom(double temperature, double diameter, int n_trials, std::uint64_t seed, cpu::WidomPotential tag);
    /// @brief Release cached snapshot storage and streams.
    ~Widom();

    /// @brief Accumulate a batch without changing the host.
    /// @param frame Complete periodic orthorhombic snapshot in reduced LJ units.
    void sample(const cpu::Frame& frame);
    /// @brief Clear totals and restart the seed sequence.
    void reset() { state_.reset(); }
    /// @brief Count attempted insertions.
    /// @return Attempts including exclusions.
    [[nodiscard]] long long n_insertions() const { return state_.n_insertions(); }
    /// @brief Read the mean Boltzmann weight.
    /// @return Dimensionless mean, zero before sampling.
    [[nodiscard]] double boltzmann_avg() const { return state_.boltzmann_avg(); }
    /// @brief Read the excess chemical potential.
    /// @return Reduced energy, NaN until a finite trial occurs.
    [[nodiscard]] double mu_ex() const { return state_.mu_ex(); }

  private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
    cpu::Widom state_;
};
} // namespace ATV::cuda
