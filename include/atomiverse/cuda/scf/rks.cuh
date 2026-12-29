#pragma once
#include <cmath>
#include <optional>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cuda::scf
{
/// @brief Closed-shell molecular LSDA energy on the Fine grid.
class RKS : public cuda::Driver<ATV::scf::Phase>
{
  public:
    /// @brief Select the molecular Hamiltonian.
    /// @param basis Cartesian s/p STO-3G for H, C, N, O and F.
    /// @param xc Slater exchange and VWN5 correlation (LSDA).
    /// @param charge Net molecular charge [e].
    RKS(cpu::scf::BasisSet basis, cpu::xc::XCType xc, int charge = 0);
    // Registered stages borrow this driver.
    RKS(const RKS&) = delete;
    RKS& operator=(const RKS&) = delete;
    ~RKS() override = default;
    /// @brief Selected orbital basis.
    [[nodiscard]] cpu::scf::BasisSet basis() const { return basis_; }
    /// @brief Exchange and correlation functional.
    [[nodiscard]] cpu::xc::XCType xc() const { return xc_; }
    /// @brief Molecular charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Set the convergence thresholds.
    /// @param tol Change of the physical energy [Ha], > 0.
    /// @param residual Orbital-gradient norm, > 0; no value takes sqrt(tol).
    void set_convergence(double tol, std::optional<double> residual = {});
    /// @brief Energy threshold [Ha].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Orbital-gradient threshold, derived from `tol()` unless it was set.
    [[nodiscard]] double residual_tol() const { return residual_.value_or(std::sqrt(tol_)); }
    /// @brief Cap the density updates.
    /// @param n At least 1.
    void set_max_iter(int n);
    /// @brief Cap of the density updates.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Solve and write the energy in Frame units.
    /// @param frame Nuclear geometry and atomic numbers.
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    /// @throws std::runtime_error if the iteration limit is reached.
    ATV::electronic::EnergyResult calc_energy(cpu::Frame& frame);
    /// @brief Same solve without writing the Frame.
    /// @param frame Nuclear geometry and atomic numbers.
    /// @return As above.
    ATV::electronic::EnergyResult calc_energy(const cpu::Frame& frame);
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
    struct Cycle;
    struct Stage;
    void validate_components() const override {}
    bool uses_electronic_frame() const override { return true; }
    cpu::scf::BasisSet basis_;
    cpu::xc::XCType xc_;
    int charge_;
    double tol_ = 1e-9;
    std::optional<double> residual_;
    int max_iter_ = 100;
    int iterations_ = 0;
    double energy_ = 0, count_ = 0, exc_ = 0;
    Cycle* cycle_ = nullptr;
};
} // namespace ATV::cuda::scf
