/// @file cpu/scf/internal/dhf.h
/// @brief Four-component Dirac–Hartree–Fock cycle (private).
///
/// One Dirac–Hartree–Fock cycle on l ≤ 1 shells: core Hamiltonian, metric,
/// occupation, energy and the Dirac–Coulomb blocks. The j-adapted
/// coefficients are tabulated for l = 0 and l = 1. The driver walks the cycle;
/// this type does not decide convergence.
#pragma once

#include "atomiverse/cpu/scf/internal/dhf_jk.h"
#include <map>
#include <memory>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/complex_ghf.h"

namespace ATV::cpu::scf::internal
{

/// @brief One Dirac–Hartree–Fock SCF state.
///
/// Construction is the core-Hamiltonian density (`init_guess_by_1e`:
/// `eig` of `get_hcore`, then `get_occ` / `make_rdm1`). Each later call
/// is one SCF stage. This type does not decide convergence.
class DhfCycle
{
  public:
    /// @brief Assemble `get_hcore`, `get_ovlp`, the Coulomb
    ///        integrals, and the core-Hamiltonian density.
    /// @param frame Geometry [Å], species in `kAtom_atomic_number`.
    /// @param basis Gaussian basis (l ≤ 1).
    /// @param charge Molecular charge [e].
    /// @throws std::runtime_error naming `dhf_ao_lgt1` when a shell has l > 1.
    /// @param exponents Nuclear exponents by element [Bohr⁻²].
    /// @param check_gradient Compute the occupied–virtual Fock norm on each iterate.
    /// @param with_ssss Include the small-component pair interaction.
    /// @param gaunt Include the magnetic direct and exchange terms.
    DhfCycle(const Frame& frame, BasisSet basis, int charge, const std::map<int, double>& exponents,
             bool check_gradient, bool with_ssss, bool gaunt = false);

    /// @brief Assemble the unmixed Fock matrix for a Hermitian spinor density.
    /// @return Total energy including nuclear repulsion [Hartree].
    [[nodiscard]] double build_fock(const ComplexMatrix& density_matrix);

    /// @brief Build J and K and evaluate the total energy for the
    ///        current density. Stores the total energy [Hartree].
    void fock();

    /// @brief CDIIS mix of the current Fock (`hf.get_fock` with DIIS on).
    void mix();

    /// @brief `hf.kernel` `eig`: generalized Hermitian diagonalization.
    void diagonalize();

    /// @brief `DHF.get_occ` + `hf.make_rdm1` from the orbitals just diagonalized.
    void density();

    /// @brief |ΔE| [Hartree] against the previous fock energy, or +∞ on the
    ///        first call. Records the current energy as the next baseline.
    ///        Does not decide convergence.
    double delta();

    /// Last total energy [Hartree], nuclear repulsion included.
    [[nodiscard]] double energy() const { return energy_; }
    /// Occupied–virtual Fock norm [Hartree] before mixing, when requested.
    [[nodiscard]] double gradient() const { return gradient_; }

  private:
    ComplexMatrix H;
    ComplexMatrix S4;
    ComplexMatrix P;
    ComplexMatrix F;
    GenEigen orbitals;
    HermitianDiis diis;
    std::unique_ptr<DhfJK> jk;
    ComplexMatrix orth;
    ComplexMatrix occupied;
    ComplexMatrix f_occ, left, right, fps, transformed;
    int first_occupied = 0;
    bool measure_gradient;
    double gradient_ = 0;
    int n2 = 0;
    int n_elec = 0;
    double v_nuc = 0.0;
    double energy_ = 0.0;
    double previous = 0.0;
    bool have_previous = false;
};

} // namespace ATV::cpu::scf::internal
