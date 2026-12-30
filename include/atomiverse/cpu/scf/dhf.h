/// @file cpu/scf/dhf.h
/// @brief Four-component Dirac–Hartree–Fock on j-adapted spinors.
///
/// The SCF loop is `cpu::Driver<scf::Phase>`
/// (`fock → mix → diagonalize → density → check`), the same preset shape as
/// `cpu::md::MD`. It is not a `MeanFieldMethod` (that class stores real
/// matrices).
///
/// `calc_energy(Frame&)` overwrites `kEnergy` in Frame units. `energy()` returns Hartree.
/// Point nuclei support analytic forces including small-component Coulomb terms.
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include <map>
#include <memory>
#include <optional>
#include <utility>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cpu::scf
{

/// @brief Dirac–Hartree–Fock in the kinetically balanced spinor basis.
///
/// The full Coulomb interaction includes (LL|LL), (SS|LL) and (SS|SS).
/// `calc_energy` writes the total to `kEnergy` and `kEnergyElectronic` in Frame units.
/// Shells with l > 1 throw `dhf_ao_lgt1`. The optional Gaunt interaction omits retardation.
class DHF : public cpu::Driver<ATV::scf::Phase>, public HF
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set.
    [[nodiscard]] BasisSet basis() const { return basis_; }
    /// @brief Molecular charge [e]. Electrons = ΣZ − charge.
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief |ΔE| convergence threshold [Hartree], two successive steps.
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Maximum SCF iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Construct Dirac–Hartree–Fock.
    /// @param basis_in Gaussian basis (l ≤ 1 on this path).
    /// @param charge_in Molecular charge [e].
    /// @param tol_in Energy change [Hartree].
    /// @param max_iter_in Iteration cap.
    /// @param nuclear_exponents_in Gaussian exponent [Bohr⁻²] by atomic number. Unlisted elements are point charges.
    /// @param residual_in Optional occupied–virtual Fock norm threshold [Hartree].
    /// @param with_ssss_in Include (SS|SS) without changing the nuclear model. By default only point nuclei
    /// without Gaunt include this term. False omits it without an energy correction.
    explicit DHF(BasisSet basis_in, int charge_in = 0, double tol_in = 1e-10, int max_iter_in = 80,
                 std::map<int, double> nuclear_exponents_in = {}, std::optional<double> residual_in = std::nullopt,
                 std::optional<bool> with_ssss_in = std::nullopt);

    /// @brief Set both convergence thresholds for subsequent solves.
    /// @param tol Bound on two successive energy changes [Hartree].
    /// @param residual Bound on the occupied–virtual Fock norm [Hartree], default sqrt(tol).
    void set_convergence(double tol, std::optional<double> residual = {});

    /// @brief Whether the next solve includes the small-component pair interaction.
    [[nodiscard]] bool with_ssss() const { return with_ssss_.value_or(nuclear_exponents_.empty() && !gaunt_); }

    /// @brief Gaussian nuclear charge exponents [Bohr⁻²] by atomic number.
    [[nodiscard]] const std::map<int, double>& nuclear_exponents() const { return nuclear_exponents_; }
    /// @brief Optional occupied–virtual Fock norm threshold [Hartree].
    [[nodiscard]] std::optional<double> residual() const { return residual_; }

    /// @brief Select magnetic direct and exchange terms for the next solve.
    /// @param enabled Use the Gaunt operator −α₁·α₂/r₁₂ (default false).
    /// @throws std::logic_error During an active SCF cycle.
    /// The last energy and iteration count stay available until the next solve.
    void set_gaunt(bool enabled);
    /// @brief Magnetic interaction for the next solve.
    /// @return True when Gaunt terms are enabled.
    [[nodiscard]] bool gaunt() const { return gaunt_; }

    /// @brief Evaluate the electronic attraction without an SCF or two-electron integrals.
    /// @param frame Positions in Frame units and atomic numbers.
    /// @return Normalized j-spinor V [Hartree] and raw σ·p V σ·p [Hartree/Bohr²], in shell order.
    [[nodiscard]] std::pair<linalg::CplxMatrix, linalg::CplxMatrix> nuclear_attraction(const Frame& frame) const;

    /// @brief Release a live SCF workspace. Defined in the .cpp where the
    ///        stage loop is complete.
    ~DHF() override;

    /// @brief Move. Stage pointers address a heap loop and stay valid.
    DHF(DHF&& /*other*/) noexcept;
    DHF& operator=(DHF&&) = delete;
    DHF(const DHF&) = delete;
    DHF& operator=(const DHF&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Analytic forces require the full point-nucleus Coulomb interaction without Gaunt.
    bool provides_force() const override { return nuclear_exponents_.empty() && !gaunt_ && with_ssss(); }

    /// @brief Whole-molecule evaluator: every atom on the rank.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the SCF iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter_; }

    /// @brief One SCF on the parent's Runtime. Accumulates `kEnergy` in Frame units.
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget SCF iterations; `<= 0` uses `max_iter()`.
    /// @return Iterations executed.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

    /// @brief Drop a cycle left open when a nested solve is interrupted.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Run SCF. Overwrites `kEnergy` and `kEnergyElectronic` in Frame units.
    /// @param frame Positions in Frame units, species in `kAtom_atomic_number`.
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(Frame& frame);

    /// @brief Run SCF without writing the Frame.
    /// @param frame Geometry (read only).
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame);

    /// @brief Evaluate point-nucleus forces, overwriting energy and forces in Frame units.
    /// @param frame Positions in Frame units and atomic numbers.
    /// @return Total energy [eV] and forces [eV/Å].
    /// @throws std::runtime_error for Gaussian nuclei, omitted (SS|SS), Gaunt terms or unconverged orbitals.
    GradientResult calc_forces(Frame& frame);

    /// @brief Last total energy [Hartree].
    /// @return Total energy [Hartree], nuclear repulsion included.
    double energy() const { return energy_ha_; }

    /// @brief SCF iterations of the last successful solve.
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
    /// @param result Optional force destination.
    /// @param write `Overwrite` or `None`.
    void solve(Frame& frame, Write write, GradientResult* result = nullptr);

    /// @brief Store the converged energy [Hartree] and write [eV] when asked.
    /// @param frame Energy destination.
    /// @param executed Iterations the driver walked.
    /// @param cap Iteration cap named in the failure [dimensionless].
    /// @param result Optional force destination.
    /// @param write How the total energy meets the Frame.
    /// @throws std::runtime_error when the criterion did not accept the solve.
    void commit(Frame& frame, int executed, int cap, Write write, GradientResult* result);

    BasisSet basis_;
    int charge_;
    double tol_{};
    int max_iter_;
    std::map<int, double> nuclear_exponents_;
    std::optional<double> residual_;
    std::optional<bool> with_ssss_;
    bool gaunt_ = false;
    std::unique_ptr<Loop> loop_;
    double energy_ha_ = 0.0;
    int iterations_ = 0;
};

} // namespace ATV::cpu::scf
