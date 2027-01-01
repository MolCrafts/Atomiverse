/// @file cpu/scf/complex_ghf.h
/// @brief Complex two-component Hartree–Fock (spin-orbital X2C-1e or
///        non-relativistic GHF).
///
/// The SCF loop is `cpu::Driver<scf::Phase>`
/// (`fock → mix → diagonalize → density → check`), the same preset shape as
/// `cpu::md::MD`. It is not a `MeanFieldMethod` (that class stores real
/// matrices).
///
/// `calc_energy(Frame&)` overwrites `kEnergy` [eV]. `energy()` returns Hartree.
/// `calc_forces` throws because analytic spinor nuclear gradients are unavailable.
#pragma once

#include <memory>
#include <optional>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cpu::scf
{

/// @brief Complex generalized Hartree–Fock in the spin-orbital basis.
///
/// `x2c == true` (default) builds the one-electron Hamiltonian with
/// `SpinOrbitalX2CHelper.get_hcore` / `_x2c1e_get_hcore` (scalar
/// relativity and spin–orbit). `x2c == false` is non-relativistic
/// complex GHF (`get_hcore` = block-diagonal T+V). Two-electron
/// integrals stay non-relativistic and stream directly from AO shells.
/// `calc_energy` writes `kEnergy` and `kEnergyElectronic` [eV]. `energy()` is
/// Hartree. X2C-1e requires an all-electron basis with full-rank overlap.
/// The spinor integral accepts shells through h (`kMaxLOrbital` = 5).
/// The total energy has not been validated for g and h shells.
class ComplexGHF : public cpu::Driver<ATV::scf::Phase>, public HF
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set.
    [[nodiscard]] BasisSet basis() const { return basis_; }
    /// @brief Molecular charge [e]. Electrons = ΣZ − charge.
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief |ΔE| convergence threshold [Hartree], two successive steps.
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Occupied–virtual Fock norm threshold [Ha].
    [[nodiscard]] double residual_tol() const { return residual_tol_; }
    /// @brief Maximum SCF iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Exact-two-component one-electron core when true.
    ///        False keeps the non-relativistic spin-orbital core.
    ///
    [[nodiscard]] bool x2c() const { return x2c_; }

    /// @brief Construct complex GHF.
    /// @param basis_in Gaussian basis.
    /// @param charge_in Molecular charge [e].
    /// @param tol_in Energy change [Hartree].
    /// @param max_iter_in Iteration cap.
    /// @param x2c_in True: `GHF.x2c1e`. False: non-relativistic `GHF`.
    /// @param residual Occupied–virtual Fock norm threshold [Ha], defaults to sqrt(tol_in).
    explicit ComplexGHF(BasisSet basis_in, int charge_in = 0, double tol_in = 1e-10, int max_iter_in = 80,
                        bool x2c_in = true, std::optional<double> residual = {});

    /// @brief Release a live SCF workspace. Defined in the .cpp where the
    ///        stage loop is complete.
    ~ComplexGHF() override;

    /// @brief Move. Stage pointers address a heap loop and stay valid.
    ComplexGHF(ComplexGHF&& /*other*/) noexcept;
    ComplexGHF& operator=(ComplexGHF&&) = delete;
    ComplexGHF(const ComplexGHF&) = delete;
    ComplexGHF& operator=(const ComplexGHF&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief No analytic nuclear gradient (`complex_ghf_nuclear_forces`).
    bool provides_force() const override { return false; }

    /// @brief Whole-molecule evaluator: every atom on the rank.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the SCF iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter_; }

    /// @brief One SCF on the parent's Runtime. Accumulates `kEnergy` [eV].
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget SCF iterations; `<= 0` uses `max_iter()`.
    /// @return Iterations executed.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

    /// @brief Drop a cycle left open when a nested solve is interrupted.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Run SCF. Overwrites `kEnergy` and `kEnergyElectronic` [eV].
    /// @param frame Positions [Å], species in `kAtom_atomic_number`.
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(Frame& frame);

    /// @brief Run SCF without writing the Frame.
    /// @param frame Geometry (read only).
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame);

    /// @brief Analytic forces are not implemented.
    /// @param frame Unused.
    /// @return Never returns.
    /// @throws std::runtime_error naming `complex_ghf_nuclear_forces`.
    GradientResult calc_forces(Frame& frame);

    /// @brief Last total energy [Hartree].
    /// @return Total energy [Hartree], nuclear repulsion included.
    double energy() const { return energy_ha_; }

    /// @brief SCF iterations of the last `calc_energy`.
    /// @return Iteration count [dimensionless].
    int iterations() const { return iterations_; }

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    struct Loop;
    enum class Write
    {
        None,
        Overwrite,
        Accumulate
    };

    /// @brief Standalone SCF on this driver's Runtime.
    /// @param frame Geometry in. Energy [eV] is written when `write` says so.
    /// @param write `Overwrite` or `None`.
    void solve(Frame& frame, Write write);

    /// @brief Store the converged energy [Hartree] and write [eV] when asked.
    /// @param frame Energy destination.
    /// @param executed Iterations the driver walked.
    /// @param cap Iteration cap named in the failure [dimensionless].
    /// @param write How the total energy meets the Frame.
    /// @throws std::runtime_error when the criterion did not accept the solve.
    void commit(Frame& frame, int executed, int cap, Write write);

    BasisSet basis_;
    int charge_;
    double tol_;
    int max_iter_;
    bool x2c_;
    double residual_tol_;
    std::unique_ptr<Loop> loop_;
    double energy_ha_ = 0.0;
    int iterations_ = 0;
};

} // namespace ATV::cpu::scf
