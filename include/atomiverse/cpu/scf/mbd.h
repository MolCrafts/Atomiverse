#pragma once

#include <optional>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/hirshfeld_ratio.h"
#include "atomiverse/cpu/scf/gradient_result.h"

namespace ATV::cpu::scf
{
class RHF;

/// @brief Isolated many-body dispersion with range-separated self-consistent screening.
class MBD
{
  public:
    /// @brief Choose the Fermi damping law (PBE defaults).
    /// @param beta Positive dimensionless range scale.
    /// @param damping Positive dimensionless steepness.
    explicit MBD(double beta = 0.83, double damping = 6.0);

    /// @brief Integrate Hirshfeld ratios from a fresh reference density on each call.
    /// @param reference Vacuum STO-3G RHF for H, C and O. Must outlive this object.
    /// @param beta Positive dimensionless range scale.
    /// @param damping Positive dimensionless steepness.
    explicit MBD(RHF& reference, double beta = 0.83, double damping = 6.0);

    /// @return Dimensionless range scale.
    [[nodiscard]] double beta() const { return beta_; }
    /// @return Dimensionless Fermi steepness.
    [[nodiscard]] double damping() const { return damping_; }

    /// @brief Evaluate the dispersion correction alone, leaving the Frame unchanged.
    /// @param frame Unboxed local atoms with atomic numbers, positions [Å] in electronic units.
    /// Without a reference, supply positive kAtomHirshfeldRatio values. A reference overrides this column.
    /// @return Dispersion energy [Ha].
    double calc_energy(const Frame& frame);

    /// @brief Calculate relaxed RHF + MBD forces for a neutral closed shell.
    /// @param frame Unboxed H/C/O geometry. Receives total energy and forces in Frame units.
    /// @return Total energy [eV] and forces [eV/Å]. Requires the RHF constructor.
    GradientResult calc_forces(Frame& frame);

    /// @brief Dispersion terms from a relaxed force calculation, in Frame order.
    struct Correction
    {
        GradientResult total;                ///< Relaxed dispersion alone [eV, eV/Å].
        xt::xtensor<double, 2> fixed_forces; ///< Dispersion at fixed volume ratios [Ha/Bohr].
        std::vector<double> adjoint;         ///< dE/d(V/V_free) [Ha].
    };

    /// @brief Inspect the most recent force evaluation.
    /// @return Dispersion terms. Throws before calc_forces or after an energy-only call.
    [[nodiscard]] const Correction& correction() const;

    /// @brief Static screened isotropic polarizabilities from the last successful evaluation.
    /// @return Values in Frame order [Bohr³], empty before the first evaluation.
    [[nodiscard]] const std::vector<double>& screened_alpha() const { return screened_alpha_; }

  private:
    double dispersion(const Frame& frame, const std::vector<double>& volumes, std::vector<double>& screened,
                      Correction* correction) const;
    std::optional<Correction> correction_;
    RHF* reference_ = nullptr;
    double beta_;
    double damping_;
    std::vector<double> screened_alpha_;
};
} // namespace ATV::cpu::scf
