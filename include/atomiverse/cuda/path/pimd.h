#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/core/units.h"
#include <cstdint>
#include <memory>
#include <string_view>

namespace ATV::cpu
{
class Frame;
}

namespace ATV::cuda::path
{
namespace internal
{
class PimdModes;
}

/// @brief Exact free or harmonically trapped equal-mass ring polymers.
class Pimd
{
  public:
    /// @brief Prepare a polymer for each atom in the first Frame.
    /// @param n_beads Number of beads (at least two).
    /// @param temperature Positive temperature in run units.
    /// @param dt Positive time step in run units.
    /// @param steps_per_block Positive signed 64-bit step count per block.
    /// @param seed Philox seed for the internal thermal modes.
    /// @param k_external Per-bead trap stiffness [energy/length²].
    explicit Pimd(int n_beads = 4, double temperature = 300., double dt = .5, BigInt steps_per_block = 10,
                  std::uint64_t seed = 1, double k_external = 0.);
    ~Pimd();
    /// @brief Choose the unit style of the run (default lj).
    /// @param style Unit style name.
    /// @throws std::logic_error after the first run.
    void set_units(std::string_view style);

    /// @brief Advance from the supplied centroid or continue the resident modes.
    /// @param frame Same ordered equal-mass atoms, receiving centroid positions.
    /// @param n_blocks Positive number of blocks to advance.
    void run(cpu::Frame& frame, BigInt n_blocks);
    /// @return Number of beads per atom.
    [[nodiscard]] int n_beads() const { return beads_; }
    /// @return Temperature [run units].
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Unit style of the run.
    [[nodiscard]] const units::UnitSystem& units() const { return units_; }
    /// @return Timestep [run time units].
    [[nodiscard]] double dt() const { return dt_; }
    /// @return Steps in one block.
    [[nodiscard]] BigInt steps_per_block() const { return steps_; }
    /// @return Thermal seed.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    /// @return Stiffness of the trap on each bead [energy/length²].
    [[nodiscard]] double k_external() const { return trap_; }
    /// @brief Read the spring after initialization.
    /// @return Link stiffness [energy/length²].
    [[nodiscard]] double spring_constant() const { return spring_; }
    /// @brief Read the internal mean squared displacement.
    /// @return Mean bead spread [length²].
    [[nodiscard]] double mean_bead_spread() const { return rg2_; }
    /// @brief Read the squared radius averaged over all atoms.
    /// @return Squared gyration radius [length²].
    [[nodiscard]] double radius_of_gyration_sq() const { return rg2_; }
    /// @brief Compute the free finite-bead expectation for the run mass.
    /// @return Expected squared gyration radius [length²].
    [[nodiscard]] double free_particle_rg2_analytic() const;

  private:
    const int beads_;
    const double temperature_, dt_;
    const BigInt steps_;
    const std::uint64_t seed_;
    const double trap_;
    units::UnitSystem units_ = units::UnitSystem::lj();
    double spring_ = 0, mass_ = 1, rg2_ = 0;
    const cpu::Frame* owner_ = nullptr;
    std::unique_ptr<internal::PimdModes> modes_;
};
} // namespace ATV::cuda::path
