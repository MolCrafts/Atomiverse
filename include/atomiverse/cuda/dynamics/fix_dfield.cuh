#pragma once

#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/observe/internal/polarization.cuh"
#include <cstdint>

namespace ATV::cuda::md {
namespace internal {
struct DfieldSample {
    double pz, ez, reported_ez, energy;
};
} // namespace internal

/// @brief Displacement field on owned charges in an orthorhombic cell.
/// Vacuum coupling is -D·μ. With feedback the z term becomes the
/// Zhang–Sprik electric enthalpy. Neither contributes to the virial.
class FixDfield : public cuda::Potential {
  public:
    /// @brief Set the displacement vector in the run's field units.
    /// @param Dx x field [V/Å in real and metal].
    /// @param Dy y field [V/Å in real and metal].
    /// @param Dz z field [V/Å in real and metal].
    FixDfield(double Dx, double Dy, double Dz) noexcept
        : Dx(Dx), Dy(Dy), Dz(Dz) {}
    FixDfield(const FixDfield&) = default;
    FixDfield(FixDfield&&) noexcept = default;

    /// @brief Replace field parameters while keeping the borrowed fix's
    ///        revision and device storage.
    /// @param other Source of the displacement vector and feedback flag.
    /// @return This fix.
    FixDfield& operator=(const FixDfield& other) noexcept {
        Dx = other.Dx;
        Dy = other.Dy;
        Dz = other.Dz;
        polarization_feedback = other.polarization_feedback;
        return *this;
    }

    double Dx, Dy, Dz; ///< Displacement components in run field units.
    bool polarization_feedback = false; ///< Enable constant-D feedback along z.

    std::string name() const override { return "fix_dfield"; }
    bool graph_capturable() const override { return true; }
    std::uint64_t graph_epoch() const override {
        return revision_.observe(Dx, Dy, Dz, polarization_feedback);
    }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    void build(const BuildContext& ctx) override {
        moments_.prepare(ctx, polarization_feedback);
    }
    bool supports_input_changes(InputChange) const override { return true; }
    void invalidate_inputs(InputChange, const BuildContext& ctx) override {
        moments_.prepare(ctx, polarization_feedback);
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext&) override { moments_.retrieve(); }
    void destroy(const DestroyContext&) override { moments_.release(); }

    /// @brief Read the last retrieved field contribution.
    /// @return Energy in run units.
    double last_energy() const noexcept { return moments_.host.energy; }
    /// @brief Read the last retrieved z polarization.
    /// @return Charge per area in run units.
    double last_Pz() const noexcept { return moments_.host.pz; }
    /// @brief Read the last retrieved Maxwell field.
    /// @return z field in run units.
    double last_Ez() const noexcept { return moments_.host.reported_ez; }

  private:
    mutable ATV::internal::ForceArgumentRevision revision_;
    internal::Polarization<internal::DfieldSample> moments_;
};
} // namespace ATV::cuda::md
