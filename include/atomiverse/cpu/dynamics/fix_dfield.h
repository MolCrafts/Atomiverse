/// @file cpu/dynamics/fix_dfield.h
/// @brief Displacement-field finite-field MD (MetalWalls D-field):
///        vacuum foothold and self-consistent constant-D ensemble.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/dfield.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV {
namespace cpu {
namespace md {

/// @brief Apply \(\mathbf{D}\) as an external field coupling \(U=-V\mathbf{D}\cdot\mathbf{P}\),
///        optionally with Zhang–Sprik constant-D polarization feedback along z.
///
/// Fields are in the run's LAMMPS field unit (V/Å for real and metal), as
/// for `FixEfield`, and every force is \(q\,E\,\texttt{qe2f}\) with the run's
/// `qe2f`. Default (foothold, vacuum): treat \(\mathbf{E}\equiv\mathbf{D}\)
/// for force \(F=q E\,\texttt{qe2f}\) on free charges, matching the finite-field electrolyte
/// path when \(\varepsilon=1\). For const-pot walls compose with
/// `ConstPotBO::Ex,Ey,Ez = Dx,Dy,Dz` so electrode \(Q\) sees the same field.
///
/// With `polarization_feedback = true` the z axis runs the self-consistent
/// constant-\(D_z\) ensemble (Zhang & Sprik, Phys. Rev. B 93, 144201 (2016);
/// Cox & Sprik, J. Chem. Phys. 151, 064506 (2019)): the Maxwell field
/// responds to the instantaneous itinerant polarization,
/// \(E_z = D_z - 4\pi k_e P_z/\texttt{qe2f}\) with
/// \(P_z = \sum_i q_i z_i^{u}/V\) from unwrapped coordinates, and the
/// electric-enthalpy term \(U_D = V (\texttt{qe2f}\,E_z)^2 / (8\pi k_e)\)
/// enters the energy so that
/// \(F_{i,z} = -\partial U_D/\partial z_i = q_i\,\texttt{qe2f}\,E_z\) exactly
/// (\(k_e =\) qqrd2e; \(4\pi k_e P/\texttt{qe2f}\) is a field).
/// x,y keep the foothold coupling — MetalWalls applies \(D\) along the cell
/// normal only. Berry-phase / electronic polarization is out of scope.
class FixDfield : public cpu::Bias {
  public:
    /// @param Dx Displacement field x [style field unit; V/Å real/metal]
    /// @param Dy Displacement field y [style field unit]
    /// @param Dz Displacement field z [style field unit]
    FixDfield(double Dx, double Dy, double Dz) noexcept
        : Dx(Dx), Dy(Dy), Dz(Dz) {}

    double Dx = 0.0, Dy = 0.0, Dz = 0.0;

    /// @brief Enable the self-consistent constant-\(D_z\) ensemble
    ///        (\(E_z = D_z - 4\pi k_e P_z\)); default keeps the vacuum
    ///        \(E\equiv D\) foothold.
    bool polarization_feedback = false;

    std::string name() const override { return "fix_dfield"; }

    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    /// @brief Identify field changes before the first kick of a continued run.
    /// @return Revision of the displacement vector and feedback flag.
    std::uint64_t force_revision() const override {
        return revision_.observe(Dx, Dy, Dz, polarization_feedback);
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
    mutable ATV::internal::ForceArgumentRevision revision_;
    ATV::internal::DfieldSample last_{};
};

} // namespace md
} // namespace cpu
} // namespace ATV
