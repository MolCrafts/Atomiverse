#pragma once
#include "atomiverse/cpu/scf/rhf.h"
#include <span>

namespace ATV::cpu::scf
{
/// @brief Isolated post-RHF TS with relaxed Hirshfeld forces (H, C, O).
class TkatchenkoScheffler
{
  public:
    /// @brief Borrow an RHF method for the lifetime of this property.
    /// @param hf Vacuum STO-3G RHF method.
    /// @param sr Dimensionless radius scale.
    /// @param damping Dimensionless Fermi steepness.
    TkatchenkoScheffler(RHF& hf, double sr, double damping);
    /// @brief Radius scale used in the damping function.
    /// @return Dimensionless scale factor.
    [[nodiscard]] double sr() const { return sr_; }
    /// @brief Steepness of the Fermi damping function.
    /// @return Dimensionless steepness.
    [[nodiscard]] double damping() const { return damping_; }
    /// @brief Solve RHF and integrate Hirshfeld volumes without computing forces or a TS correction.
    /// @param frame Isolated H/C/O molecule in run units. Receives the bare RHF energy in run units.
    /// @return Dimensionless third-moment ratios in Frame order.
    std::vector<double> calc_volumes(Frame& frame);
    /// @brief Solve RHF and publish the corrected energy and forces.
    /// @param frame Isolated molecule in run units (default Å).
    /// @return RHF + TS energy [eV] and forces [eV/Å].
    GradientResult calc_forces(Frame& frame);
    /// @brief Results for one atom in Frame order, in atomic units.
    struct Atom
    {
        double volume;  ///< Hirshfeld third-moment ratio.
        double alpha;   ///< Polarizability [Bohr³].
        double c6;      ///< C6 [Ha Bohr⁶].
        double radius;  ///< Effective radius [Bohr].
        double adjoint; ///< Energy derivative with respect to volume ratio [Ha].
    };
    /// @brief The dispersion part of one calculation.
    struct Correction
    {
        std::size_t grid_points = 0;         ///< Signed quadrature size before screening.
        std::vector<Atom> atoms;             ///< Scaled parameters in Frame order.
        GradientResult total;                ///< TS alone [eV and eV/Å].
        xt::xtensor<double, 2> fixed_forces; ///< TS forces at fixed volumes [Ha/Bohr].
    };
    /// @brief The dispersion part of the last `calc_forces`.
    [[nodiscard]] const Correction& correction() const { return correction_; }

  private:
    void validate_reference(const Frame& frame, std::span<std::size_t> index = {}) const;
    RHF& hf_;
    double sr_, damping_;
    Correction correction_;
};
} // namespace ATV::cpu::scf
