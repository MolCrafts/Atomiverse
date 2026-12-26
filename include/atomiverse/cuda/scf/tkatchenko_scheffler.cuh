#pragma once
#include "atomiverse/cuda/scf/rhf.cuh"

namespace ATV::cuda::scf {
/// @brief Isolated post-RHF TS with relaxed Hirshfeld forces (H, C, O).
class TkatchenkoScheffler {
  public:
    /// @brief Borrow an RHF method for the lifetime of this property.
    /// @param hf Vacuum STO-3G RHF method.
    /// @param sr Dimensionless radius scale.
    /// @param damping Dimensionless Fermi steepness.
    TkatchenkoScheffler(RHF& hf, double sr, double damping);
    /// @brief Publish corrected energy and forces, reusing a matching RHF force result.
    /// @param frame Isolated molecule in run units (default Å).
    /// @return RHF + TS energy [eV] and forces [eV/Å].
    cpu::scf::GradientResult run(cpu::Frame& frame);
    /// @brief Results for one atom in Frame order, in atomic units.
    struct Atom {
        double volume; ///< Hirshfeld third-moment ratio.
        double alpha;  ///< Polarizability [Bohr³].
        double c6;     ///< C6 [Ha Bohr⁶].
        double radius; ///< Effective radius [Bohr].
        double
            adjoint; ///< Energy derivative with respect to volume ratio [Ha].
    };
    std::size_t grid_points = 0; ///< Signed quadrature size before screening.
    std::vector<Atom> atoms;     ///< Scaled parameters of the last calculation.
    cpu::scf::GradientResult correction; ///< TS alone [eV and eV/Å].
    xt::xtensor<double, 2> fixed_forces; ///< Fixed-volume TS forces [Ha/Bohr].
  private:
    RHF& hf_;
    double sr_, damping_;
};
} // namespace ATV::cuda::scf
