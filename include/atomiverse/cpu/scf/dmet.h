/// @file cpu/scf/dmet.h
/// @brief One-shot density matrix embedding with interacting baths.
#pragma once

#include <vector>

namespace ATV::cpu
{
class Frame;
namespace scf
{
class RHF;

/// @brief One embedding calculation, ordered by increasing group bit.
struct DMETResult
{
    double e_tot{};                        ///< Total energy including nuclear repulsion [Ha].
    std::vector<int> fragment_ids;         ///< Values of atoms.group_mask.
    std::vector<double> fragment_energies; ///< Electronic shares [Ha], excluding nuclear repulsion.
    std::vector<int> bath_counts;          ///< Entangled spatial orbitals per fragment.
    std::vector<int> core_counts;          ///< Frozen doubly occupied orbitals per fragment.
    double max_residual{};                 ///< Largest normalized impurity CI residual [Ha].
};

/// @brief Molecular one-shot DMET in symmetric Löwdin orbitals, with zero correlation and chemical potentials.
class DMET
{
  public:
    /// @brief Borrow a molecular restricted Hartree–Fock reference.
    /// @param rhf All-electron RHF with direct Coulomb and no density fitting. Must outlive this method.
    explicit DMET(RHF& rhf) : rhf_(rhf) {}

    /// @brief Converge RHF, rebuild each bath and solve the embedded ground states.
    /// @param frame Geometry in run units and one positive atoms.group_mask bit per atom. Receives the total in run units.
    /// @return Total, electronic shares and residual [Ha] with orbital counts.
    DMETResult calc_energy(Frame& frame);

  private:
    RHF& rhf_;
};

/// @brief Half-filled Hubbard model with the hopping determinant as the one-shot DMET reference.
class HubbardDMET
{
  public:
    /// @brief Set the uniform nearest-neighbour and on-site terms.
    /// @param t Positive hopping amplitude [Ha]. Each undirected bond contributes -t.
    /// @param u On-site interaction [Ha].
    HubbardDMET(double t, double u);
    /// @brief Hopping amplitude [Ha].
    [[nodiscard]] double t() const { return t_; }
    /// @brief On-site interaction [Ha].
    [[nodiscard]] double u() const { return u_; }
    /// @brief Solve an even, gapped graph at half filling.
    /// @param frame One atom per site, one bond per edge and one positive atoms.group_mask bit per site.
    /// Receives the energy in run units.
    /// @return Electronic total, shares and residual [Ha] with orbital counts.
    DMETResult calc_energy(Frame& frame) const;

  private:
    double t_, u_;
};
} // namespace scf
} // namespace ATV::cpu
