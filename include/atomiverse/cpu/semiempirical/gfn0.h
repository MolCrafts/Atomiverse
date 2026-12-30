/// @file cpu/semiempirical/gfn0.h
/// @brief GFN0-xTB energy, analytic nuclear forces, and FD Hessian (H/C/N/O/P/S).
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::semiempirical
{

/// @brief GFN0-xTB non-SCC energy, EEQ charges and analytic forces for H/C/N/O/P/S.
///
/// Each evaluation replaces kAtom_charge with the Hamiltonian EEQ charges
/// [e], including energy-only calls. D4 uses its own internal charges.
///
/// Production GFN0 (Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv 2019,
/// DOI 10.26434/chemrxiv.8326202.v1): erf coordination number, electronegativity
/// equilibration charges, one extended-Hückel diagonalization of a
/// CN- and charge-shifted Hamiltonian, classical repulsion, two-body D4(BJ)
/// and the polar-bond short-range correction. Not SCC-DFTB; not GFN1/GFN2.
/// Static tables: `basis_data/gfn0_tables.h` (H/C/N/O/P/S). Unsupported Z throws.
///
/// Units on the public surface: energy [eV], positions [Å], forces [eV/Å].
///
/// @code
///   cpu::semiempirical::GFN0 gfn0;
///   gfn0.calc_forces(frame);
///   eval.on(evaluate::Phase::evaluate).add(std::move(gfn0));
///   // FD Hessian of the analytic G: cpu::vib::Hessian + on(vib::Phase::force).
/// @endcode
class GFN0 : public cpu::Semiempirical, public cpu::QmEvaluator
{
  public:
    /// @brief GFN0-xTB with restricted integer occupations at zero temperature.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless), at least one.
    /// @throws std::invalid_argument if multiplicity is nonpositive.
    explicit GFN0(int charge = 0, int multiplicity = 1);

    /// @brief Net molecular charge, the constraint of the charge equilibration.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Spin multiplicity.
    /// @return One plus the number of singly occupied orbitals.
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    [[nodiscard]] std::string name() const override { return "gfn0"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

  private:
    std::vector<double> eeq_lu_;
    std::vector<int> eeq_pivots_;
    std::vector<std::array<double, 3>> residual_derivative_;
    struct Basis;
    std::shared_ptr<Basis> basis_;
    std::vector<double> gradient_, cn_gradient_, lambda_;
    int charge_;
    int multiplicity_;
};

} // namespace ATV::cpu::semiempirical
