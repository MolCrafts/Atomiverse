/// @file All-electron periodic restricted Kohn-Sham energies.
#pragma once
#include "atomiverse/electronic/energy_result.h"
#include <vector>
namespace ATV::cpu
{
class Frame;
namespace gpw
{
/// @brief A single restricted Gamma-point solution in atomic units.
struct GapwResult : ATV::electronic::EnergyResult
{
    std::vector<double> occupied_ha; ///< Doubly occupied eigenvalues [Ha].
    double trace_ps = 0;             ///< Overlap-weighted electron count.
    double electrons_grid = 0;       ///< Integrated soft plus local correction [electrons].
};

/// @brief Neutral closed-shell periodic PBE with the DZVP-ALL basis for H, C and O.
class GapwRks
{
  public:
    /// @param cutoff_ry Finest density cutoff [Ry] for four grids, relative cutoff 60 Ry.
    /// @param tol Energy change [Ha], commutator [Ha] and density tolerance.
    /// @param max_iter Maximum number of iterations.
    explicit GapwRks(double cutoff_ry = 900, double tol = 1e-10, int max_iter = 100);
    /// @brief Check the species and cell and record the electronic composition.
    /// @param frame Local atoms with atomic numbers and periodic orthorhombic cell.
    void build(const Frame& frame);
    /// @brief Solve at the current geometry and publish the converged total in Frame units.
    /// @param frame Atoms with the same species in the same order as at build.
    /// @return Energy, occupied levels and reconstructed populations.
    GapwResult calc_energy(Frame& frame) const;
    /// @return Finest density cutoff [Ry].
    [[nodiscard]] double cutoff_ry() const { return cutoff_ry_; }
    /// @return SCF tolerance in atomic units.
    [[nodiscard]] double tol() const { return tol_; }
    /// @return Iteration limit.
    [[nodiscard]] int max_iter() const { return max_iter_; }

  private:
    double cutoff_ry_, tol_;
    int max_iter_;
    std::vector<int> species_;
};
} // namespace gpw
} // namespace ATV::cpu
