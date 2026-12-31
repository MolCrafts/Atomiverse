/// @file cpu/multiscale/internal/embedded_step.h
/// @brief One reversible trial of a thermomechanical embedded cluster.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/embedded_eam.h"
#include "atomiverse/cpu/multiscale/internal/embedded_fields.h"
#include "atomiverse/cpu/multiscale/internal/j2_brick.h"
#include "atomiverse/cpu/multiscale/internal/sliding_transfer.h"
#include "atomiverse/cpu/multiscale/internal/thermal_step.h"

namespace ATV::cpu::multiscale::internal
{

/// One replaced site before projection. Tag and species share the explicit atoms' convention.
struct EmbeddedSite
{
    TagInt tag{};
    Vec3 reference, position, velocity;
};

/// Select the projected elastic response of the reference bonds in place of a plastic material.
struct ProjectedElasticity
{
};

/// One macro endpoint. Atomic quantities use increasing tag order, solid quantities use mesh order.
struct EmbeddedState
{
    EmbeddedValues values;
    std::vector<Vec3> fast_force, slow_force; ///< Nodal forces, including supports [eV/Angstrom].
    std::vector<J2Cell> cells;
    double potential{}, reference{}; ///< Fast energy and constant isolated reference energy [eV].
    double dissipation{}, heat{};    ///< Cumulative plastic loss and heat into atoms [eV].
    Vec3 impulse = Vec3::zeros();    ///< Cumulative support impulse [eV fs/Angstrom].
    Vec3 angular_impulse = Vec3::zeros(), material_impulse = Vec3::zeros(); ///< Support and small-strain terms [eV fs].
    SlidingWeights footprint;                                               ///< Last step only. Empty at projection.
    ThermalContact contact{}; ///< Last exchange, including all temperatures before diffusion.
    double previous_dissipation{},
        previous_heat{};       ///< Cumulative values before this increment [eV]. Zero at projection.
    double projected_energy{}; ///< Slow quadratic energy [eV]. Zero for the plastic material.
};

/// @brief Symmetric slow kicks enclosing four fast Verlet steps and one terminal heat exchange.
/// Single-species, nonperiodic, electronic units. Use exclusively on a dedicated, live CPU Frame.
/// This boundary allocates and is independent of the ordinary dynamics force and energy caches.
class EmbeddedStep
{
  public:
    /// Identifies exactly one trial. A stale handle never grants access to a later retry.
    class Attempt
    {
        friend class EmbeddedStep;
        explicit Attempt(const std::shared_ptr<const EmbeddedState>& state) : state_(state) {}
        std::weak_ptr<const EmbeddedState> state_;
    };

    /// @brief Immutable in-memory endpoint with its original model and a copy of the paired Frame.
    /// Copies share only saved data. A checkpoint can outlive the source Frame and step.
    class Checkpoint
    {
      public:
        // Suppress implicit moves. Copying an rvalue shares the immutable
        // endpoint and leaves both handles usable.
        ~Checkpoint() = default;

        /// @return An independent copy suitable for resuming this endpoint.
        [[nodiscard]] Frame frame() const;

        /// Versioned electronic-units endpoint. Store the checksum separately with the trusted job and step.
        /// CRC-64 detects accidental damage. It does not authenticate a record.
        struct Record
        {
            std::vector<std::byte> bytes;
            std::uint64_t checksum{};
        };

        /// @return The immutable model identity and committed fields in canonical tag and mesh order.
        [[nodiscard]] Record record() const;

        /// @brief Recover another endpoint using this freshly projected step-zero checkpoint as the template.
        /// Use the same build, machine and floating-point environment. Only embedded fields are recovered.
        /// Unrelated Frame columns and metadata come from the template. Supply only trusted records.
        /// @throws std::invalid_argument For damage, a different model or a nonzero template.
        [[nodiscard]] Checkpoint restore(const Record& saved) const;

      private:
        friend class EmbeddedStep;
        Checkpoint(const Frame& frame, const EmbeddedStep& step);
        struct Data;
        std::shared_ptr<const Data> data_;
    };

    /// @brief Fit the replaced sites and publish their projected solid once, at step zero.
    /// @param frame Explicit atoms and a rectilinear Hex8 mesh with x fastest. Zero initial motion of the solid.
    /// @param sites Lower cluster in the same species, with disjoint tags, positions [Angstrom] and speeds [Angstrom/fs].
    /// @param free_mass Lumped masses of the free node suffix [eV fs²/Angstrom²].
    /// @param potential Name of the tabulated analytic potential for the Frame species.
    /// @param cutoff Interaction radius [Angstrom].
    /// @param width Width of the switch to zero [Angstrom].
    /// @param capacity Maximum simultaneous bonds in the combined cluster.
    /// @param young Young's modulus [eV/Angstrom³].
    /// @param poisson Poisson ratio.
    /// @param yield Initial yield strength [eV/Angstrom³].
    /// @param hardening Isotropic hardening modulus [eV/Angstrom³].
    /// @param volumetric_capacity Heat capacity per volume [eV/K/Angstrom³].
    /// @param conductivity Isotropic conductivity [eV/fs/K/Angstrom].
    /// @param conductance Contact conductance for the entire selected patch [eV/fs/K].
    /// @param dt Fast time step [fs]. One accepted increment advances by 4 dt.
    EmbeddedStep(Frame& frame, std::span<const EmbeddedSite> sites, std::span<const double> free_mass,
                 std::string_view potential, double cutoff, double width, int capacity, double young, double poisson,
                 double yield, double hardening, double volumetric_capacity, double conductivity, double conductance,
                 double dt);

    /// @brief Use the projected reference stiffness instead of the four plastic material parameters.
    /// The same grid, masses, potential and thermal parameters apply. Check both free stiffness blocks
    /// at the macro step before publishing the fitted fields. This does not guarantee dynamic stability.
    /// The resulting endpoint has no plastic cells or dissipation and cannot be checkpointed.
    EmbeddedStep(Frame& frame, std::span<const EmbeddedSite> sites, std::span<const double> free_mass,
                 std::string_view potential, double cutoff, double width, int capacity, ProjectedElasticity elasticity,
                 double volumetric_capacity, double conductivity, double conductance, double dt);

    /// @brief Resume a committed endpoint without fitting or advancing it.
    /// @param frame Exclusively owned copy of the checkpoint Frame. Complete atom rows may be reordered.
    /// @param saved Sole source of model parameters, material history and committed forces.
    /// @throws std::invalid_argument If the supplied Frame does not match. The Frame is never modified.
    EmbeddedStep(Frame& frame, const Checkpoint& saved);

    /// @brief Save the committed endpoint and its paired Frame. Finish any trial first.
    /// @throws std::logic_error For a pending trial or projected elasticity, std::invalid_argument for a mismatched Frame.
    [[nodiscard]] Checkpoint checkpoint(const Frame& frame) const;

    ~EmbeddedStep() = default;
    EmbeddedStep(const EmbeddedStep&) = delete;
    EmbeddedStep& operator=(const EmbeddedStep&) = delete;

    /// @return The committed endpoint, valid until the next successful commit.
    [[nodiscard]] const EmbeddedState& accepted() const { return *accepted_; }

    /// @brief Evaluate one full tentative increment without modifying the committed state or Frame.
    /// @return A single-use handle. Discard or commit before the next trial.
    [[nodiscard]] Attempt trial(const Frame& frame);

    /// @return The trial endpoint, valid only while the attempt is pending.
    [[nodiscard]] const EmbeddedState& candidate(const Attempt& attempt) const;

    /// @brief Consume the current attempt. A failed publication leaves both accepted states unchanged.
    void commit(Frame& frame, const Attempt& attempt);

    /// @brief Reject the attempt without advancing the clock or the material history.
    void discard(const Attempt& attempt);

  private:
    struct Reference;
    struct Plasticity
    {
        double young, poisson, yield, hardening;
    };
    EmbeddedStep(Frame& frame, std::span<const EmbeddedSite> sites, std::span<const double> free_mass,
                 std::string_view potential, double cutoff, double width, int capacity,
                 std::optional<Plasticity> plasticity, double volumetric_capacity, double conductivity,
                 double conductance, double dt);
    void prepare_potential();
    void projected(EmbeddedState& state, std::span<const Vec3> displacement) const;
    void fast(EmbeddedState& state);
    void assemble(EmbeddedState& state) const;
    void kick(EmbeddedState& state, bool slow) const;
    void update_material(EmbeddedState& state) const;
    void advance(EmbeddedState& state);

    EmbeddedFields fields_;
    std::vector<double> free_mass_;
    double mass_, dt_, integrated_;
    std::optional<J2Increment> material_;
    std::vector<double> slow_stiffness_;
    std::vector<J2Brick> bricks_;
    ThermalDiffusion solid_;
    std::shared_ptr<const Reference> reference_;
    std::unique_ptr<EmbeddedEAM> potential_;
    std::shared_ptr<const EmbeddedState> accepted_, pending_;
    std::uint64_t generation_{};
};

} // namespace ATV::cpu::multiscale::internal
