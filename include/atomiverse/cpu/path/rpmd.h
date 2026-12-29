#pragma once
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/path/internal/static_forces.h"
#include "atomiverse/cpu/replica/replica_set.h"
#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ATV::cpu::path
{
/// @brief Physical-mass ring polymer with unwrapped bead coordinates.
///
/// A free or trapped ring moves by one exact rotation of its modes. With
/// evaluators the ring is an MD run whose integrator kicks the beads and
/// rotates the free ring. Fast forces act on every bead and slow forces
/// may use a contracted ring. Local PILE optionally thermostats all modes.
/// Periodic beads share a fixed cell (fully periodic for triclinic cells).
/// The centroid averages unwrapped coordinates. At run boundaries each
/// bead and the centroid store wrapped r and image n with q = r + H n,
/// where the columns of H are lattice vectors.
class Rpmd
{
  public:
    /// @brief Initialize a deterministic ring.
    /// @param beads Number of copies (at least two).
    /// @param temperature Spring temperature in run units.
    /// @param dt Time increment in run units.
    /// @param trap Isotropic stiffness in energy per squared length.
    /// @param system Run units.
    Rpmd(int beads, double temperature, double dt, double trap = 0, units::UnitSystem system = units::UnitSystem::lj());
    /// @brief Enable local PILE on an interacting ring before its first run.
    /// @param tau_centroid Positive finite centroid relaxation time in run time units.
    /// @param seed Seed for independent Gaussian streams on the full ring.
    void set_local_pile(double tau_centroid, std::uint64_t seed = 1);
    /// @brief Centroid thermostat setting.
    /// @return Relaxation time in run time units, absent for microcanonical dynamics.
    [[nodiscard]] std::optional<double> tau_centroid() const
    {
        return pile_ ? std::optional{pile_->tau} : std::nullopt;
    }
    /// @brief Local PILE random stream setting.
    /// @return Seed, absent for microcanonical dynamics.
    [[nodiscard]] std::optional<std::uint64_t> pile_seed() const
    {
        return pile_ ? std::optional{pile_->seed} : std::nullopt;
    }
    /// @brief Append an evaluator before the first run. Every bead gets a copy.
    /// @param evaluator Component, or a method that carries its own loop.
    /// @throws std::invalid_argument With a trap.
    template <std::copy_constructible Evaluator>
    void set_evaluator(const Evaluator& evaluator)
    {
        for (int b = 0; b < p_; ++b)
            evaluators(b).set_evaluator(Evaluator(evaluator));
    }
    /// @brief Install the neighbor list of the pair evaluators on every bead.
    /// @param list Neighbor list, copied for every bead.
    template <std::copy_constructible List>
    void set_neighbor(const List& list)
    {
        for (int b = 0; b < p_; ++b)
            evaluators(b).set_neighbor(List(list));
    }
    /// @brief Append an evaluator of the slow forces on projected beads.
    /// @param evaluator Component, copied for every projected bead.
    /// @param contracted_beads Odd count below P or P for identity, the same
    ///        in every call.
    /// @throws std::invalid_argument With a trap.
    template <std::copy_constructible Evaluator>
    void set_slow_evaluator(const Evaluator& evaluator, int contracted_beads)
    {
        for (int a = 0; a < contracted_beads || a == 0; ++a)
            slow_evaluators(a, contracted_beads).set_evaluator(Evaluator(evaluator));
    }
    /// @brief Mount evaluators and a neighbor list on one bead, for components
    ///        that cannot be copied. Give all beads the same ones.
    /// @param bead Zero-based bead.
    /// @return Evaluator and neighbor slots of that bead, open until the
    ///         first run.
    Evaluate& evaluators(int bead);
    /// @brief Mount slow evaluators and their neighbor list on one projected bead.
    /// @param bead Zero-based projected bead.
    /// @param contracted_beads Odd count below P or P for identity, the same
    ///        in every call.
    /// @return Evaluator and neighbor slots of that bead, open until the
    ///         first run.
    Evaluate& slow_evaluators(int bead, int contracted_beads);
    /// @brief Supply independent initial coordinates and velocities in bead order.
    /// @param frames Matching Frames in run units.
    /// @param infer_images If true, anchor bead zero and infer shortest Cartesian links.
    ///        Ties or winding require explicit images. The default honors every
    ///        image counter, including zero, even for long links.
    void initialize(std::vector<Frame> frames, bool infer_images = false);
    /// @brief Advance or initialize at zero steps.
    /// @param frame Same centroid Frame throughout, receiving mean positions, velocities and physical forces.
    /// @param steps Additional steps.
    void run(Frame& frame, BigInt steps);
    /// @brief Inspect one physical copy after run.
    /// @param index Zero-based bead.
    /// @return Bead in run units.
    [[nodiscard]] const Frame& bead(int index) const;
    /// @brief Ring size.
    /// @return Number of physical copies.
    [[nodiscard]] int beads() const { return p_; }
    /// @brief Completed integration steps.
    /// @return Exact cumulative count.
    [[nodiscard]] BigInt steps() const { return steps_; }
    /// @brief Physical potential.
    /// @return Sum over copies in run energy units.
    [[nodiscard]] double potential() const { return potential_; }
    /// @brief Cyclic spring energy.
    /// @return Sum over links in run energy units.
    [[nodiscard]] double spring() const { return spring_; }
    /// @brief Physical kinetic energy.
    /// @return Sum over copies in run energy units.
    [[nodiscard]] double kinetic() const { return kinetic_; }
    /// @brief Extensive Hamiltonian.
    /// @return Total energy in run units.
    [[nodiscard]] double total_energy() const { return potential_ + spring_ + kinetic_; }

  private:
    int p_;
    double temperature_, dt_, trap_;
    units::UnitSystem units_;
    using Passes = std::vector<std::unique_ptr<internal::StaticForces>>;
    Evaluate& slot(Passes& passes, int count, int index);
    void assemble(const units::UnitSystem& system, double omega, double scale);
    void start_ring(const Frame& frame);
    void collect_centroid(Frame& frame, double omega2, double scale, bool interacting);

    struct PileSettings
    {
        double tau;
        std::uint64_t seed;
    };
    std::optional<PileSettings> pile_;
    Passes fast_, slow_;
    bool infer_images_ = false, failed_ = false;
    std::vector<Frame> initial_;
    std::unique_ptr<ReplicaSet> band_;
    std::unique_ptr<Frame> centroid_; ///< Bound to md_, which borrows the ring.
    std::unique_ptr<md::MD> md_;
    const Frame* owner_ = nullptr;
    FrameInputSnapshot written_;
    BigInt steps_ = 0;
    double potential_ = 0, spring_ = 0, kinetic_ = 0;
};
} // namespace ATV::cpu::path
