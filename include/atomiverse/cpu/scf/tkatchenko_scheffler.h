#pragma once
#include "atomiverse/cpu/scf/rhf.h"
#include <optional>
#include <span>
#include <variant>

namespace ATV::cpu::scf
{
class RKS;
/// @brief Isolated post-SCF TS for H, C and O. Relaxed forces use RHF or PBE RKS.
class TkatchenkoScheffler
{
  public:
    /// @brief Borrow an RHF method for the lifetime of this property.
    /// @param hf Vacuum STO-3G RHF method.
    /// @param sr Dimensionless radius scale.
    /// @param damping Dimensionless Fermi steepness.
    TkatchenkoScheffler(RHF& hf, double sr, double damping);
    /// @brief Borrow a neutral vacuum PBE/STO-3G reference on the Fine grid.
    /// @param ks RKS method that outlives this property.
    /// @param sr Dimensionless radius scale.
    /// @param damping Dimensionless Fermi steepness.
    TkatchenkoScheffler(RKS& ks, double sr, double damping);
    /// @brief Radius scale used for Fermi damping.
    /// @return Dimensionless scale.
    [[nodiscard]] double sr() const { return sr_; }
    /// @brief Steepness of the Fermi damping function.
    /// @return Dimensionless steepness.
    [[nodiscard]] double damping() const { return damping_; }
    /// @brief Solve RHF and integrate Hirshfeld volumes without computing forces or a TS correction.
    /// @param frame Isolated H/C/O molecule in run units. Receives the bare RHF energy in run units.
    /// @return Dimensionless third-moment ratios in Frame order.
    std::vector<double> calc_volumes(Frame& frame);
    /// @brief Solve RKS once and write the corrected energy in Frame units.
    /// @param frame Isolated molecule in run units (default Å). Forces are unchanged.
    /// @return Total [Ha] with the bare reference's convergence and iteration count.
    ATV::electronic::EnergyResult calc_energy(Frame& frame);
    /// @brief Solve RHF or PBE RKS and publish the corrected energy and forces.
    /// @param frame Isolated molecule in run units (default Å). A failed RKS response leaves it unchanged.
    /// @return Reference + TS energy [eV] and forces [eV/Å].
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
    /// @brief The last successful correction. A failed RKS solve invalidates its result.
    /// @return TS contribution with force arrays populated only by calc_forces.
    [[nodiscard]] const Correction& correction() const;

  private:
    friend class MBD;
    static internal::IntegralView solve_rhf(RHF& hf, Frame& frame, GradientResult* forces);
    template <class Method>
    static void validate_reference(const Method& method, const Frame& frame, std::span<std::size_t> index = {});
    template <bool forces, class Method>
    auto calculate_(Method& method, Frame& frame);
    std::variant<RHF*, RKS*> reference_;
    double sr_, damping_;
    std::optional<Correction> correction_;
};
} // namespace ATV::cpu::scf
