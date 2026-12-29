#pragma once

#include "atomiverse/core/internal/dfield.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/observe/internal/polarization.cuh"
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ATV::cuda::md
{
/// @brief Displacement field on owned charges in an orthorhombic cell.
/// Vacuum coupling is -D·μ. With feedback the z term becomes the
/// Zhang–Sprik electric enthalpy. Neither contributes to the virial.
class FixDfield : public cuda::Potential
{
  public:
    /// @brief Set the displacement vector in the run's field units.
    /// @param Dx x field [V/Å in real and metal].
    /// @param Dy y field [V/Å in real and metal].
    /// @param Dz z field [V/Å in real and metal].
    FixDfield(double Dx, double Dy, double Dz) { set_field(Dx, Dy, Dz); }
    FixDfield(const FixDfield&) = default;
    FixDfield(FixDfield&&) noexcept = default;

    /// @brief Replace field parameters while keeping the borrowed fix's
    ///        revision and device storage.
    /// @param other Source of the displacement vector and feedback flag.
    /// @return This fix.
    FixDfield& operator=(const FixDfield& other) noexcept
    {
        Dx_ = other.Dx_;
        Dy_ = other.Dy_;
        Dz_ = other.Dz_;
        polarization_feedback_ = other.polarization_feedback_;
        return *this;
    }
    /// @brief The same as copying: the target keeps its revision and storage.
    /// @param other Source of the displacement vector and feedback flag.
    /// @return This fix.
    FixDfield& operator=(FixDfield&& other) noexcept { return *this = std::as_const(other); }
    ~FixDfield() override = default;

    /// @brief Replace the displacement field.
    /// @param Dx Component along x [run electric field].
    /// @param Dy Component along y [run electric field].
    /// @param Dz Component along z [run electric field].
    void set_field(double Dx, double Dy, double Dz)
    {
        if (!std::isfinite(Dx) || !std::isfinite(Dy) || !std::isfinite(Dz))
            throw std::invalid_argument("FixDfield: field Dx, Dy, Dz must be finite [run electric field]");
        Dx_ = Dx;
        Dy_ = Dy;
        Dz_ = Dz;
    }
    /// @return Field component along x [run electric field].
    [[nodiscard]] double Dx() const noexcept { return Dx_; }
    /// @return Field component along y [run electric field].
    [[nodiscard]] double Dy() const noexcept { return Dy_; }
    /// @return Field component along z [run electric field].
    [[nodiscard]] double Dz() const noexcept { return Dz_; }

    /// @brief Choose the self-consistent constant-\(D_z\) ensemble
    ///        (\(E_z = D_z - 4\pi k_e P_z\)). By default \(E\equiv D\),
    ///        the vacuum coupling.
    /// @param feedback Whether the field along z responds to the polarization.
    void set_polarization_feedback(bool feedback) noexcept { polarization_feedback_ = feedback; }
    /// @return Whether the field along z responds to the polarization.
    [[nodiscard]] bool polarization_feedback() const noexcept { return polarization_feedback_; }

    std::string name() const override { return "fix_dfield"; }
    bool graph_capturable() const override { return true; }
    std::uint64_t graph_epoch() const override
    {
        return revision_.observe(Dx_, Dy_, Dz_, static_cast<int>(polarization_feedback_));
    }
    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }
    void build(const BuildContext& ctx) override { moments_.prepare(ctx, polarization_feedback_); }
    bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx) override
    {
        moments_.prepare(ctx, polarization_feedback_);
    }
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext& ctx) override { moments_.retrieve(ctx); }
    void destroy(const DestroyContext& ctx) override { moments_.release(ctx); }

    /// @brief Read the last retrieved field contribution.
    /// @return Energy in run units.
    double last_energy() const noexcept { return moments_.host().energy; }
    /// @brief Read the last retrieved z polarization.
    /// @return Charge per area in run units.
    double last_Pz() const noexcept { return moments_.host().pz; }
    /// @brief Read the last retrieved Maxwell field.
    /// @return z field in run units.
    double last_Ez() const noexcept { return moments_.host().reported_ez; }

  private:
    double Dx_ = 0.0, Dy_ = 0.0, Dz_ = 0.0;
    bool polarization_feedback_ = false;
    mutable ATV::internal::ForceArgumentRevision revision_;
    internal::Polarization<ATV::internal::DfieldSample> moments_;
};
} // namespace ATV::cuda::md
