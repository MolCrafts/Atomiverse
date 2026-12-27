#pragma once
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/driver/driver.cuh"

namespace ATV::cuda::scf {
/// @brief Closed-shell molecular LSDA and PBE energies on the MatchPySCF grid.
class RKS : public cuda::Driver<ATV::scf::Phase> {
  public:
    /// @brief Select the molecular Hamiltonian.
    /// @param basis Cartesian s/p STO-3G for H, C, N, O and F.
    /// @param xc LSDA or PBE.
    /// @param charge Net molecular charge [e].
    RKS(cpu::scf::BasisSet basis, cpu::xc::XCType xc, int charge = 0);
    // Registered stages borrow this driver.
    RKS(RKS&&) = delete;
    /// @brief Selected orbital basis.
    const cpu::scf::BasisSet basis;
    /// @brief Exchange and correlation functional.
    const cpu::xc::XCType xc;
    /// @brief Molecular charge [e].
    const int charge;
    /// @brief Physical energy change threshold [Ha].
    double tol = 1e-9;
    /// @brief Orbital gradient threshold. Negative selects sqrt(tol).
    double conv_tol_grad = -1;
    /// @brief Maximum density updates.
    int max_iter = 100;
    /// @brief Solve and write the energy in Frame units.
    /// @param frame Nuclear geometry and atomic numbers.
    /// @throws std::runtime_error if the iteration limit is reached.
    void run(cpu::Frame& frame);
    /// @brief Solve PBE including moving-grid response and write Frame forces.
    /// @param frame Nuclear geometry and atomic numbers.
    /// @return Energy [eV] and forces [eV/Å].
    cpu::scf::GradientResult forces(cpu::Frame& frame);
    /// @brief Report the accepted total.
    /// @return Energy [Ha].
    double energy() const;
    /// @brief Report the accepted grid count.
    /// @return Integrated density [electrons].
    double grid_electrons() const;
    /// @brief Report the accepted XC term.
    /// @return Grid energy [Ha].
    double grid_xc_energy() const;
    /// @brief Number of updates to acceptance.
    /// @return Zero if convergence failed.
    int iterations() const { return iterations_; }

  private:
    void solve(cpu::Frame& frame, cpu::scf::GradientResult* gradient);
    struct Cycle;
    struct Stage;
    void validate_components() const override {}
    bool uses_electronic_frame() const override { return true; }
    int iterations_ = 0;
    double energy_ = 0, count_ = 0, exc_ = 0;
    Cycle* cycle_ = nullptr;
};
} // namespace ATV::cuda::scf
