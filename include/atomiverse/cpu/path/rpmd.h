#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/replica/replica_set.h"
#include <memory>

namespace ATV::cpu::path {
/// @brief Microcanonical physical-mass ring polymer with unwrapped bead coordinates.
class Rpmd {
  public:
    /// @brief Initialize a deterministic ring.
    /// @param beads Number of copies (at least two).
    /// @param temperature Spring temperature in run units.
    /// @param dt Time increment in run units.
    /// @param trap Isotropic stiffness in energy per squared length.
    /// @param system Run units.
    Rpmd(int beads, double temperature, double dt, double trap = 0,
         units::UnitSystem system = units::UnitSystem::lj());
    /// @brief Select native harmonic bonds before starting.
    /// @param K Energy per squared length by raw type.
    /// @param r0 Equilibrium length by raw type.
    void set_evaluator(std::vector<double> K, std::vector<double> r0);
    /// @brief Evaluate a second or sole harmonic group on projected beads.
    /// @param K Energy per squared length by raw bond type.
    /// @param r0 Equilibrium length by raw bond type.
    /// @param contracted_beads Odd count below P or P for identity.
    void set_slow_evaluator(std::vector<double> K, std::vector<double> r0,
                            int contracted_beads);
    /// @brief Select single-species periodic Lennard-Jones interactions.
    /// @param epsilon Well depth in energy units.
    /// @param sigma Zero crossing in length units.
    /// @param cutoff Truncation distance in length units.
    /// @param shift Subtract the potential at cutoff from each included pair.
    void set_evaluator(double epsilon, double sigma, double cutoff,
                       bool shift = true);
    /// @brief Supply independent initial coordinates and velocities in bead order.
    /// @param frames Matching Frames in run units.
    /// @param infer_images Lift shortest cyclic links when image columns were absent.
    void initialize(std::vector<Frame> frames, bool infer_images = false);
    /// @brief Advance or initialize at zero steps.
    /// @param frame Same centroid Frame throughout, receiving mean positions, velocities and physical forces.
    /// @param steps Additional steps.
    void run(Frame& frame, BigInt steps);
    /// @brief Inspect one physical copy after run.
    /// @param index Zero-based bead.
    /// @return Bead in run units.
    const Frame& bead(int index) const;
    /// @brief Completed integration steps.
    /// @return Exact cumulative count.
    BigInt steps() const { return steps_; }
    /// @brief Physical potential.
    /// @return Sum over copies in run energy units.
    double potential() const { return potential_; }
    /// @brief Cyclic spring energy.
    /// @return Sum over links in run energy units.
    double spring() const { return spring_; }
    /// @brief Physical kinetic energy.
    /// @return Sum over copies in run energy units.
    double kinetic() const { return kinetic_; }
    /// @brief Extensive Hamiltonian.
    /// @return Total energy in run units.
    double total_energy() const { return potential_ + spring_ + kinetic_; }

  private:
    int p_;
    double temperature_, dt_, trap_;
    units::UnitSystem units_;
    void check_bonds(const std::vector<double>& K,
                     const std::vector<double>& r0) const;
    std::vector<double> K_, r0_, slow_K_, slow_r0_;
    int contracted_ = 0;
    double epsilon_ = 0, sigma_ = 0, cutoff_ = 0;
    bool shift_ = true, infer_images_ = false;
    std::vector<Frame> initial_;
    std::unique_ptr<ReplicaSet> band_;
    const Frame* owner_ = nullptr;
    FrameInputSnapshot written_;
    BigInt steps_ = 0;
    double potential_ = 0, spring_ = 0, kinetic_ = 0;
};
} // namespace ATV::cpu::path
