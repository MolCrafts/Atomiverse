/// @file cpu/path/pimd.h
/// @brief Free and harmonically trapped ring polymers in normal modes.
#pragma once

#include "atomiverse/core/unit_system.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/internal/local_pile.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"

namespace ATV::cpu::path
{

/// @brief Ring-polymer MD preset propagated exactly in its harmonic modes.
///
/// Internal modes start in the conditional canonical distribution. The input
/// supplies centroid positions and velocities. Only positions are written back.
/// For any other force field use `Rpmd` with its evaluators.
class Pimd
{
  public:
    /// @brief Set the parameters for one polymer trajectory.
    /// @param n_beads Trotter number P (≥ 2).
    /// @param temperature Temperature [run units] (> 0).
    /// @param dt Timestep [run time units] (> 0).
    /// @param steps_per_block MD steps between outer blocks.
    /// @param seed Thermal seed.
    /// @param k_external Per-bead trap [energy/length²]; 0 = free particle.
    explicit Pimd(int n_beads = 4, double temperature = 300.0, double dt = 0.5, BigInt steps_per_block = 10,
                  std::uint64_t seed = 1, double k_external = 0.0);

    /// @brief Choose the unit style of the run (default lj).
    /// @param style Unit style name.
    /// @throws std::logic_error after the first run.
    void set_units(std::string_view style);

    /// @brief Enable local PILE for free or trapped modes before the first run.
    /// Each step brackets the harmonic rotation with independent Gaussian
    /// velocity updates.
    /// @param tau_centroid Finite positive centroid relaxation time [run time units].
    /// @return Nothing.
    void set_local_pile(double tau_centroid);

    /// @brief Advance a polymer, continuing on the same Frame and parameters.
    /// @param frame Nonempty equal-mass system in run units, receiving centroid positions.
    /// @param n_blocks Positive number of blocks to advance.
    void run(cpu::Frame& frame, BigInt n_blocks);

    /// @return Trotter number P.
    [[nodiscard]] int n_beads() const { return n_beads_; }
    /// @return Temperature [run units].
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Unit style of the run.
    [[nodiscard]] const units::UnitSystem& units() const { return units_; }
    /// @return Timestep [run time units].
    [[nodiscard]] double dt() const { return dt_; }
    /// @return Steps in one block.
    [[nodiscard]] BigInt steps_per_block() const { return steps_per_block_; }
    /// @return Thermal seed.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    /// @return Stiffness of the trap on each bead [energy/length²], 0 for a free particle.
    [[nodiscard]] double k_external() const { return k_external_; }
    /// @return Link stiffness [energy/length²].
    [[nodiscard]] double spring_constant() const { return k_spring_; }
    /// @return Mean squared bead displacement from the centroid [length²].
    [[nodiscard]] double mean_bead_spread() const { return rg2_; }
    /// @return Squared gyration radius averaged over atoms [length²].
    [[nodiscard]] double radius_of_gyration_sq() const { return rg2_; }
    /// @return Free finite-bead expectation for the run mass [length²].
    [[nodiscard]] double free_particle_rg2_analytic() const;

  private:
    void ensure_built_(cpu::Frame& frame);
    void collapse_centroid_(cpu::Frame& out);

    int n_beads_;
    double temperature_;
    double dt_;
    BigInt steps_per_block_;
    std::uint64_t seed_;
    double k_external_;
    units::UnitSystem units_ = units::UnitSystem::lj();

    std::unique_ptr<internal::PimdModes> modes_;
    double tau_centroid_ = 0;
    std::unique_ptr<internal::LocalPile> pile_;
    const Frame* owner_ = nullptr;
    double k_spring_ = 0;
    std::vector<TagInt> mode_tags_;
    double rg2_ = 0;
    double mass_amu_ = 1.0;
    bool built_ = false;
};

} // namespace ATV::cpu::path
