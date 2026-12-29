/// @file cpu/scf/solvent.h
/// @brief Continuum solvent attached beside a mean-field method.
///
/// `WithSolvent` owns the mean-field method and the solvent model. The reaction
/// field enters the potential and the energy of the wrapper, not fields of the
/// base `RHF` class.
///
/// Density fitting stays an SCF Fock selector (`MeanFieldMethod::set_density_fitting`), not a
/// post-HF type.
#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

namespace ATV::cpu::scf
{

/// @brief Mean-field method plus a continuum solvent.
///
/// Owns the method. `calc_energy` / `calc_forces` bind the solvent onto the private SCF
/// reaction-field slot, then call the method. Gas phase is an unwrapped
/// method, not `eps = 0` on `MeanFieldMethod`.
/// @tparam Method Concrete mean-field type (`RHF`, `UHF`, `RKS`, `UKS`, …).
template <typename Method>
class WithSolvent
{
  public:
    /// @brief Take ownership of a method and attach a continuum solvent.
    /// @param method Mean-field method (moved).
    /// @param model Solvent model.
    /// @param eps Dielectric constant ε (dimensionless), finite and > 0.
    WithSolvent(Method method, SolventModel model, double eps) : mf_(std::move(method)), model_(model), eps_(eps)
    {
        if (!(eps > 0) || !std::isfinite(eps))
            throw std::invalid_argument("WithSolvent: eps must be finite and positive");
        bind_();
    }

    /// @brief The method in the solvent, for its settings and results. Solve with
    ///        `WithSolvent::calc_energy`.
    [[nodiscard]] Method& mf() { return mf_; }
    /// @copydoc mf()
    [[nodiscard]] const Method& mf() const { return mf_; }
    /// @brief Solvent model.
    [[nodiscard]] SolventModel model() const { return model_; }
    /// @brief Dielectric constant ε (dimensionless).
    [[nodiscard]] double eps() const { return eps_; }

    /// @brief Scale the van der Waals radii of the cavity.
    /// @param scale Factor on the modified Bondi radii (dimensionless), > 0.
    void set_radii_scale(double scale)
    {
        if (!(scale > 0) || !std::isfinite(scale))
            throw std::invalid_argument("WithSolvent::set_radii_scale: radii_scale must be finite and positive");
        radii_scale_ = scale;
    }
    /// @brief Factor on the modified Bondi radii (dimensionless).
    [[nodiscard]] double radii_scale() const { return radii_scale_; }

    /// @brief SCF with the reaction field in the Fock build.
    /// @param frame Geometry [Å]. Energy [eV] written to `kEnergy`.
    /// @param guess Optional density guess.
    /// @return Total free energy [Hartree] and convergence record.
    ATV::electronic::EnergyResult calc_energy(Frame& frame, const SCFInitialGuess* guess = nullptr)
    {
        bind_();
        return mf_.calc_energy(frame, guess);
    }

    /// @brief Const-geometry SCF. Does not write Frame meta.
    /// @param frame Geometry [Å], left untouched.
    /// @param guess Optional density guess.
    /// @return Total free energy [Hartree] and convergence record.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame, const SCFInitialGuess* guess = nullptr)
    {
        bind_();
        return mf_.calc_energy(frame, guess);
    }

    /// @brief Free-energy forces [eV/Å], including ΔG_el.
    ///
    /// The mean-field terms are analytic; the derivative of ΔG_el at fixed density is a central
    /// difference of the cavity and the surface potentials.
    /// @param frame Geometry. Forces and energy written on the frame.
    /// @param guess Optional density guess.
    /// @return Forces and total free energy.
    GradientResult calc_forces(Frame& frame, const SCFInitialGuess* guess = nullptr)
    {
        bind_();
        return mf_.calc_forces(frame, guess);
    }

    /// @brief Electrostatic solvation free energy of the most recent run.
    /// @return ΔG_el [Hartree].
    [[nodiscard]] double e_solvent() const { return mf_.e_solvent_; }

  private:
    void bind_()
    {
        mf_.solvent_eps_ = eps_;
        mf_.solvent_radii_scale_ = radii_scale_;
        // f(ε) = (ε − 1)/(ε + x). IEF-PCM does not read x.
        mf_.solvent_x_ = model_ == SolventModel::COSMO ? 0.5 : 0.0;
        mf_.solvent_model_ = model_;
    }

    Method mf_;
    SolventModel model_;
    double eps_;
    double radii_scale_ = 1.2;
};

} // namespace ATV::cpu::scf
