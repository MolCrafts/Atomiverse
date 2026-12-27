/// @file cpu/path/pimd.h
/// @brief Free and harmonically trapped ring polymers in normal modes.
#pragma once

#include "atomiverse/core/unit_system.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/path/internal/local_pile.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include "atomiverse/cpu/path/ring_polymer_spring.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Ring-polymer MD preset with exact harmonic modes or custom bead programs.
///
/// Internal modes start in the conditional canonical distribution. The input
/// supplies centroid positions and velocities. Only positions are written back.
/// A custom program builder selects nested Verlet MD instead of exact modes.
class Pimd {
  public:
    /// @brief Trotter number P (≥ 2).
    int n_beads = 4;
    /// @brief Temperature in run units (> 0).
    double temperature = 300.0;
    /// @brief LAMMPS `units` of every bead program (default lj).
    units::UnitSystem units = units::UnitSystem::lj();
    /// @brief Timestep in run units (> 0).
    double dt = 0.5;
    /// @brief MD steps between outer bookkeeping.
    int steps_per_block = 10;
    /// @brief Thermal seeds.
    std::uint64_t seed = 1;
    /// @brief Optional external harmonic trap k |r|²/2 in run units; 0 = free.
    double k_external = 0.0;

    /// @brief Set the parameters for one polymer trajectory.
    /// @param n_beads Trotter number P (≥ 2).
    /// @param temperature Temperature [run units] (> 0).
    /// @param dt Timestep [run time units] (> 0).
    /// @param steps_per_block MD steps between outer blocks.
    /// @param seed Thermal seed.
    /// @param k_external Per-bead trap [energy/length²]; 0 = free particle.
    explicit Pimd(int n_beads = 4, double temperature = 300.0, double dt = 0.5,
                  int steps_per_block = 10, std::uint64_t seed = 1,
                  double k_external = 0.0);

    /// @brief Callback adding forces to each nested MD program.
    using ProgramBuilder = void (*)(cpu::md::MD& md, int bead_index,
                                    void* user);
    /// @brief Select custom nested MD before the first run.
    /// @param builder Callback or null for exact harmonic propagation.
    /// @param user Borrowed callback data.
    void set_program_builder(ProgramBuilder builder, void* user = nullptr);

    /// @brief Enable local PILE for free or trapped modes before the first run.
    /// Each step brackets the harmonic rotation with independent Gaussian
    /// velocity updates. Incompatible with custom bead programs.
    /// @param tau_centroid Finite positive centroid relaxation time [run time units].
    /// @return Nothing.
    void set_local_pile(double tau_centroid);

    /// @brief Advance a polymer, continuing on the same Frame and parameters.
    /// @param frame Nonempty equal-mass system in run units, receiving centroid positions.
    /// @param n_blocks Positive number of blocks to advance.
    void run(cpu::Frame& frame, int n_blocks);

    /// @return Actual replica count after expansion, requested count before.
    int n_beads_count() const {
        return modes_ ? modes_->beads_ : band_ ? band_->size() : n_beads;
    }
    /// @return Link stiffness [energy/length²].
    double spring_constant() const { return k_spring_; }
    /// @return Mean squared bead displacement from the centroid [length²].
    double mean_bead_spread() const { return rg2_; }
    /// @return Squared gyration radius averaged over atoms [length²].
    double radius_of_gyration_sq() const { return rg2_; }
    /// @return Free finite-bead expectation for the run mass [length²].
    double free_particle_rg2_analytic() const;

  private:
    void validate_() const;
    void ensure_built_(cpu::Frame& frame);
    void propagate_();
    void collapse_centroid_(cpu::Frame& out);
    static double compute_k_spring_(double temperature_K, int n_beads,
                                    double mass_amu,
                                    const units::UnitSystem& u);

    ProgramBuilder builder_ = nullptr;
    void* builder_user_ = nullptr;
    std::unique_ptr<internal::PimdModes> modes_;
    double tau_centroid_ = 0;
    std::unique_ptr<internal::LocalPile> pile_;
    const Frame* owner_ = nullptr;
    double trap_ = 0;
    std::unique_ptr<ReplicaSet> band_;
    std::vector<std::unique_ptr<RingPolymerSpring>> springs_;
    std::vector<std::unique_ptr<cpu::md::MD>> programs_;
    double k_spring_ = 0;
    std::vector<TagInt> mode_tags_;
    double rg2_ = 0;
    double mass_amu_ = 1.0;
    bool built_ = false;
};

} // namespace path
} // namespace cpu
} // namespace ATV
