/// @file cpu/multiscale/internal/embedded_fields.h
/// @brief Bind one hot projection and its accepted increments to a dedicated electronic-units Frame.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/thermal_surface.h"

namespace ATV::cpu::multiscale::internal
{

/// Explicit atoms in increasing tag order, followed by solid fields in mesh order.
struct EmbeddedValues
{
    std::vector<Vec3> positions, velocities, forces; ///< Angstrom, Angstrom/fs and eV/Angstrom.
    std::vector<Vec3> displacement, node_velocity;   ///< Angstrom and Angstrom/fs.
    std::vector<double> temperatures;                ///< Absolute nodal temperatures [K].
    BigInt step{};                                   ///< Accepted macro steps since projection.
};

/// @brief Read and publish the fields of a single-species nonperiodic cluster and its insulated solid.
/// The caller owns the accepted snapshot and step history. Only atomic kinetic observables are
/// published on the Frame. Potential energy, virial and ordinary dynamics totals remain unused.
class EmbeddedFields
{
  public:
    /// @param frame Complete, exclusively owned Frame. Keep it alive for the entire binding.
    /// At step zero provide zero forces, kinetic placeholders and zero solid motion.
    /// @throws std::invalid_argument For missing, inconsistent or unsupported fields.
    explicit EmbeddedFields(const Frame& frame);

    [[nodiscard]] const EmbeddedValues& initial() const { return initial_; }
    [[nodiscard]] const ThermalSurface& surface() const { return surface_; }
    [[nodiscard]] std::span<const TagInt> tags() const { return tags_; }
    /// @return Indices of the thermal atoms in increasing tag order.
    [[nodiscard]] std::span<const int> patch() const { return patch_; }
    /// @return Number of clamped nodes at the start of the mesh.
    [[nodiscard]] std::size_t held() const { return held_; }
    /// @return Common atomic mass [amu].
    [[nodiscard]] double mass() const { return mass_; }
    [[nodiscard]] int atomic_number() const { return number_; }

    /// @brief Require an exact match to the accepted fields, allowing complete atom row permutations.
    void check(const Frame& frame, const EmbeddedValues& accepted) const;

    /// @brief Recheck, then write the projected state or one complete increment. No change on failure.
    /// Pass initial() itself as accepted only for projection, which preserves atomic positions and velocities.
    /// All later calls take the owner's committed snapshot, including the projected state at step zero.
    void publish(Frame& frame, const EmbeddedValues& accepted, const EmbeddedValues& next) const;

  private:
    friend class EmbeddedStep;
    // Rebind only together with the accepted endpoint retained by the step.
    EmbeddedFields(const Frame& frame, EmbeddedFields source, const EmbeddedValues& accepted);

    // Only on a private copy of a freshly projected checkpoint.
    void restore(Frame& frame, const EmbeddedValues& projected, const EmbeddedValues& next) const;

    [[nodiscard]] std::vector<int> rows(const Frame& frame, const EmbeddedValues& accepted) const;

    const Frame* frame_;
    Mat3 cell_;
    ThermalSurface surface_;
    EmbeddedValues initial_;
    std::vector<TagInt> tags_;
    std::vector<int> patch_;
    std::size_t held_{};
    double mass_{};
    int number_{}, type_{};
};

} // namespace ATV::cpu::multiscale::internal
