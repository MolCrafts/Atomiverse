/// @file cpu/dynamics/fix_dfield.h
/// @brief Displacement-field finite-field MD (constant-D field): vacuum
///        foothold and self-consistent constant-D ensemble.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/dfield.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Apply \(\mathbf{D}\) as an external field coupling \(U=-V\mathbf{D}\cdot\mathbf{P}\),
///        optionally with Zhang–Sprik constant-D polarization feedback along z.
///
/// Fields are in the run's field unit (V/Å for real and metal), as for
/// `FixEfield`, and every force is \(q\,E\,\texttt{qe2f}\) with the run's
/// `qe2f`. Default (foothold, vacuum): treat \(\mathbf{E}\equiv\mathbf{D}\)
/// for force \(F=q E\,\texttt{qe2f}\) on free charges, matching the finite-field electrolyte
/// path when \(\varepsilon=1\). For const-pot walls compose with
/// `ConstPotBO::set_field(Dx, Dy, Dz)` so electrode \(Q\) sees the same field.
///
/// With `set_polarization_feedback(true)` the z axis runs the self-consistent
/// constant-\(D_z\) ensemble (Zhang & Sprik, Phys. Rev. B 93, 144201 (2016);
/// Cox & Sprik, J. Chem. Phys. 151, 064506 (2019)): the Maxwell field
/// responds to the instantaneous itinerant polarization,
/// \(E_z = D_z - 4\pi k_e P_z/\texttt{qe2f}\) with
/// \(P_z = \sum_i q_i z_i^{u}/V\) from unwrapped coordinates, and the
/// electric-enthalpy term \(U_D = V (\texttt{qe2f}\,E_z)^2 / (8\pi k_e)\)
/// enters the energy so that
/// \(F_{i,z} = -\partial U_D/\partial z_i = q_i\,\texttt{qe2f}\,E_z\) exactly
/// (\(k_e =\) qqrd2e; \(4\pi k_e P/\texttt{qe2f}\) is a field). x,y keep the
/// foothold coupling (\(D\) acts along the cell normal). Berry-phase /
/// electronic polarization is out of scope.
class FixDfield : public cpu::Bias
{
  public:
    /// @param Dx Displacement field x [style field unit; V/Å real/metal]
    /// @param Dy Displacement field y [style field unit]
    /// @param Dz Displacement field z [style field unit]
    FixDfield(double Dx, double Dy, double Dz) { set_field(Dx, Dy, Dz); }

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

    std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    /// @brief Identify field changes before the first kick of a continued run.
    /// @return Revision of the displacement vector and feedback flag.
    std::uint64_t force_revision() const override
    {
        return revision_.observe(Dx_, Dy_, Dz_, static_cast<int>(polarization_feedback_));
    }

    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    double last_energy() const noexcept { return last_.energy; }
    /// @brief Itinerant cell polarization \(\sum q_i z_i^{u} / V\) z-component
    ///        [charge/area]
    double last_Pz() const noexcept { return last_.pz; }
    /// @brief Maxwell field applied along z [style field unit]: \(D_z\) on
    ///        the foothold path, \(D_z - 4\pi k_e P_z/\texttt{qe2f}\) under
    ///        polarization feedback.
    double last_Ez() const noexcept { return last_.reported_ez; }

  private:
    double Dx_ = 0.0, Dy_ = 0.0, Dz_ = 0.0;
    bool polarization_feedback_ = false;
    mutable ATV::internal::ForceArgumentRevision revision_;
    ATV::internal::DfieldSample last_{};
};

} // namespace ATV::cpu::md
