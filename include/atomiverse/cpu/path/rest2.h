#pragma once
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/cpu/frame/frame.h"
#include <array>
#include <map>
#include <memory>

namespace ATV::cpu::path
{
/// @brief Binary membership, 1 for solute and 0 for solvent.
inline constexpr ColKey<int> kAtomSolute{"atoms", "solute", kDynamicFieldId, ColDType::Int};

/// @brief Fixed-temperature REST2 exchange in metal units, with uniform or type-dependent interactions.
class Rest2
{
  public:
    /// @brief Energies in eV before and after a proposed configuration swap.
    struct Decision
    {
        double ui_x, uj_y, ui_y,
            uj_x;                           ///< Slot energies on the two configurations.
        double probability;                 ///< Metropolis probability.
        bool accepted;                      ///< True when the draw was below probability.
        std::array<double, 3> components_x; ///< Unscaled A, B, C for input x [eV].
        std::array<double, 3> components_y; ///< Unscaled A, B, C for input y [eV].
    };
    /// @brief Define the common Hamiltonian. Directly bonded pairs are excluded.
    /// @param temperature Common bath temperature [K].
    /// @param epsilon LJ well depth [eV].
    /// @param sigma LJ diameter [Å].
    /// @param cutoff Unshifted LJ and direct Coulomb cutoff [Å].
    /// @param coulomb Electrostatic coefficient [eV Å/e²].
    /// @param spring Bond stiffness [eV/Å²] for U=k(r-r0)²/2.
    /// @param length Equilibrium bond length [Å].
    Rest2(double temperature, double epsilon, double sigma, double cutoff, double coulomb, double spring,
          double length);
    /// @brief Define a typed Hamiltonian with direct bond exclusions.
    /// @param temperature Common bath temperature [K].
    /// @param coeffs One explicit row per unordered atoms.type pair [eV, Å], including diagonals.
    /// @param cutoff Common unshifted LJ and direct Coulomb cutoff [Å].
    /// @param coulomb Electrostatic coefficient [eV Å/e²].
    /// @param bond_coeffs Bond type to (spring [eV/Å²], length [Å]) for U=k(r-r0)²/2.
    Rest2(double temperature, std::vector<LJTypeCoeff> coeffs, double cutoff, double coulomb,
          std::map<int, std::pair<double, double>> bond_coeffs);
    /// @brief Inspect the supplied LJ rows in input order with their original type IDs.
    /// @return Well depths [eV], diameters and optional cutoffs [Å]. Uniform LJ uses one (0, 0) row.
    [[nodiscard]] const std::vector<LJTypeCoeff>& coeffs() const { return coeffs_; }
    /// @brief Inspect the harmonic parameters by bond type.
    /// @return Type IDs mapped to (spring [eV/Å²], length [Å]). Uniform bonds use type 1.
    [[nodiscard]] const std::map<int, std::pair<double, double>>& bond_coeffs() const { return bond_coeffs_; }
    /// @brief Write potential energy, forces and configurational virial.
    /// @param frame Periodic configuration with atoms.solute, charges, masses and tags.
    /// @param lambda Positive dimensionless slot parameter.
    /// @return Potential energy [eV].
    double evaluate(Frame& frame, double lambda) const;
    /// @brief Replay a proposed exchange, writing both final slot results.
    /// @param x First configuration, metal units.
    /// @param y Second configuration, same system by tag.
    /// @param li First slot lambda.
    /// @param lj Second slot lambda.
    /// @param draw Uniform variate in [0,1).
    /// @return Four trial energies and the exchange decision.
    Decision attempt(Frame& x, Frame& y, double li, double lj, double draw) const;

  private:
    double beta_, cutoff_, coulomb_;
    std::map<int, std::pair<double, double>> bond_coeffs_;
    std::map<int, int> type_ids_; // Empty for the uniform Hamiltonian.
    std::vector<LJPairCoeff> lj_;
    struct Neighborhood;
    struct LastNeighborhood;
    std::shared_ptr<LastNeighborhood> neighborhood_; ///< Shared by copies; replicas on other threads read it.
    std::vector<LJTypeCoeff> coeffs_;
    struct State;
    struct Pairs;
};
} // namespace ATV::cpu::path
