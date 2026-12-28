/// @file cpu/scf/solvent.h
/// @brief Continuum solvent attached beside a mean-field method.
///
/// `WithSolvent` owns the mean-field method and the solvent model. The reaction
/// field enters the potential and the energy of the wrapper, not fields of the
/// base `RHF` class. `mf()` reaches the wrapped method.
///
/// Density fitting stays an SCF Fock selector (`MeanFieldMethod::ri`), not a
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
    /// @param model C-PCM, COSMO (with `set_screening(0.5)`) or IEF-PCM.
    /// @param eps Dielectric constant ε (finite, > 0, dimensionless).
    WithSolvent(Method method, SolventModel model, double eps) : mf_(std::move(method)), model_(model), eps_(eps)
    {
        if (!(eps > 0) || !std::isfinite(eps))
            throw std::invalid_argument("WithSolvent: eps must be finite and > 0");
        bind_();
    }

    /// @brief Scale the Bondi radii that build the cavity.
    /// @param radii_scale Multiplier (finite, > 0, dimensionless, default 1.2).
    void set_radii_scale(double radii_scale)
    {
        if (!(radii_scale > 0) || !std::isfinite(radii_scale))
            throw std::invalid_argument("WithSolvent: radii_scale must be finite and > 0");
        radii_scale_ = radii_scale;
    }

    /// @brief Set x of the conductor screening f(ε) = (ε−1)/(ε+x).
    ///        IEF-PCM has its own factor and ignores it.
    /// @param x Finite and >= 0 (dimensionless): 0 is C-PCM (default), 0.5 COSMO.
    void set_screening(double x)
    {
        if (!(x >= 0) || !std::isfinite(x))
            throw std::invalid_argument("WithSolvent: x must be finite and >= 0");
        x_ = x;
    }

    /// @brief The owned mean-field method: set its basis, charge and tolerance here.
    ///        `mf().calc_energy` leaves the solvent out, `calc_energy` includes it.
    [[nodiscard]] Method& mf() { return mf_; }
    /// @brief The owned mean-field method, for its results.
    [[nodiscard]] const Method& mf() const { return mf_; }
    /// @brief Solvent model.
    [[nodiscard]] SolventModel model() const { return model_; }
    /// @brief Dielectric constant ε (dimensionless).
    [[nodiscard]] double eps() const { return eps_; }
    /// @brief Multiplier on the Bondi radii (dimensionless).
    [[nodiscard]] double radii_scale() const { return radii_scale_; }
    /// @brief x of the conductor screening (dimensionless).
    [[nodiscard]] double x() const { return x_; }

    /// @brief SCF with the reaction field in the Fock build.
    /// @param frame Geometry [Å]. Energy [eV] written to `kEnergy`.
    /// @param guess Optional density guess.
    void calc_energy(Frame& frame, const SCFInitialGuess* guess = nullptr)
    {
        bind_();
        mf_.calc_energy(frame, guess);
    }

    /// @brief Const-geometry SCF. Does not write Frame meta.
    /// @param frame Geometry [Å], left untouched.
    /// @param guess Optional density guess.
    void calc_energy(const Frame& frame, const SCFInitialGuess* guess = nullptr)
    {
        bind_();
        mf_.calc_energy(frame, guess);
    }

    /// @brief Analytic free-energy forces [eV/Å], including ΔG_el.
    /// @param frame Geometry. Forces and energy written on the frame.
    /// @param guess Optional density guess.
    /// @return Forces and total free energy.
    GradientResult calc_forces(Frame& frame, const SCFInitialGuess* guess = nullptr)
    {
        bind_();
        return mf_.calc_forces(frame, guess);
    }

    /// @brief Electrostatic solvation free energy of the most recent run.
    /// @return ΔG_el [Hartree]. 0 when `eps == 0`.
    [[nodiscard]] double e_solvent() const { return mf_.e_solvent_; }

  private:
    void bind_()
    {
        mf_.solvent_eps_ = eps_;
        mf_.solvent_radii_scale_ = radii_scale_;
        mf_.solvent_x_ = x_;
        mf_.solvent_model_ = model_;
    }

    Method mf_;
    SolventModel model_;
    double eps_;
    double radii_scale_ = 1.2;
    double x_ = 0.0;
};

} // namespace ATV::cpu::scf
