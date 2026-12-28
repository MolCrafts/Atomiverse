/// @file cpu/semiempirical/gfn1.h
/// @brief GFN1-xTB energy, analytic nuclear forces, and FD Hessian (H/C/N/O).
#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/qm_engine.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {
namespace semiempirical {

/// @brief GFN1-xTB Helmholtz free energy and analytic nuclear forces for H/C/N/O.
///
/// First-generation Grimme extended tight-binding (Grimme, Bannwarth,
/// Shushkov, *J. Chem. Theory Comput.* **13**, 1989 (2017), DOI
/// 10.1021/acs.jctc.7b00118): EHT Hamiltonian on Stewart STO-nG overlap,
/// shell-resolved Klopman–Ohno SCC, on-site third-order \(\Gamma q^3\),
/// exponential pair repulsion, and D3(BJ) dispersion with the GFN1 damping
/// set. Hydrogen is double-ζ (1s+2s, 2s orthogonalized). Static tables in
/// `basis_data/gfn1_tables.h` cover Z = 1, 6, 7, 8 only.
///
/// Closed-form \(F=-\nabla A\) (Hellmann–Feynman + Pulay, CN/shell-poly
/// chains, \(\partial\gamma/\partial R\), pair repulsion, D3). Shared orbitals
/// allow distinct spin populations. Frame energy and forces use the run units. The method reports
/// energies in eV and entropy in units of the Boltzmann constant.
///
/// Oracle: **xtb** (never OpenMOPAC / DFTB+). Pins:
/// `regressions/semiempirical/gfn1-xtb/` (energy),
/// `regressions/semiempirical/gfn1-xtb/` (forces),
/// `regressions/semiempirical/gfn2-xtb/` (FD Hessian).
///
/// @code
///   cpu::Evaluate eval;
///   cpu::semiempirical::GFN1 gfn1;
///   gfn1.with_forces = true;
///   eval.on(evaluate::Phase::evaluate).add(std::move(gfn1));
///   // FD Hessian of the analytic G: cpu::vib::Hessian + on(vib::Phase::force).
/// @endcode
class GFN1 : public cpu::Semiempirical, public cpu::QmEngine {
  public:
    /// @brief SCC residual tolerance on max |Δq| over shells [e].
    double scc_tol = 1e-8;
    /// @brief Maximum SCC iterations (dimensionless). Exhausting it throws.
    int max_scc = 250;
    /// @brief Anderson charge-mixing relaxation β ∈ (0,1] (dimensionless).
    double mix_beta = 0.4;
    /// @brief Net molecular charge [e] (subtracted from valence electron count).
    const int charge;
    /// @brief Spin multiplicity 2S+1. Open shells conserve each spin separately.
    const int multiplicity;
    /// @brief When true, add analytic forces F=−∇A in run units on launch.
    bool with_forces = false;

    /// @brief Electronic temperature [K]. At or below 0.1 K, use integer filling.
    /// Open shells use the xtb 6.8.0 thermal constant [3.166808578545117e-6 Eh/K].
    const double electronic_temperature;

    /// @brief GFN1-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless).
    /// @param electronic_temperature Finite, nonnegative electronic temperature [K].
    explicit GFN1(int charge = 0, int multiplicity = 1,
                  double electronic_temperature = 0);

    /// @brief Compute Helmholtz free energy without changing forces.
    /// @param frame Molecular geometry and output energy in Frame units.
    void run(cpu::Frame& frame);

    /// @brief Compute Helmholtz free energy and replace forces with −∇A.
    /// @param frame Molecular geometry and output energy and forces in Frame units.
    void forces(cpu::Frame& frame);

    std::string name() const override { return "gfn1"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    std::string qm_engine_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

    /// @brief Spin-summed occupations in ascending orbital energy order.
    /// @return Electrons per orbital, valid until the next evaluation.
    std::span<const double> last_occupations() const { return occupations_; }
    /// @brief Mulliken charges in Frame order.
    /// @return Charges [e], valid until the next evaluation.
    std::span<const double> last_charges() const { return charges_; }
    /// @brief Accepted density trace.
    /// @return Tr(PS) [electrons].
    double last_electron_count() const { return electron_count_; }
    /// @brief Electronic entropy.
    /// @return S/kB [dimensionless].
    double last_entropy() const { return entropy_; }
    /// @brief Total energy before the electronic entropy correction.
    /// @return Internal energy [eV].
    double last_internal_energy() const { return internal_energy_; }
    /// @brief Last Helmholtz free energy.
    /// @return U − TS [eV].
    double last_energy() const { return energy_; }
    /// @brief Last SCC residual max|Δq_shell| [e].
    double last_scc_residual() const { return scc_residual_; }
    /// @brief SCC iterations of the last solve.
    int last_scc_iterations() const { return scc_iterations_; }

  private:
    struct Workspace;
    std::shared_ptr<Workspace> work_;
    std::vector<double> occupations_, charges_;
    double electron_count_ = 0, entropy_ = 0, internal_energy_ = 0;
    double energy_ = 0;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
};

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
