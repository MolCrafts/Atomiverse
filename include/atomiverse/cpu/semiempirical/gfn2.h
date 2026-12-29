/// @file cpu/semiempirical/gfn2.h
/// @brief GFN2-xTB energy, analytic nuclear forces, and FD Hessian (H/C/N/O/F).
#pragma once

#include <array>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief GFN2-xTB energy and analytic nuclear forces for H/C/N/O/F
///        (Bannwarth, Ehlert, Grimme, JCTC 2019).
///
/// Restricted molecular energy with integer occupations at 0 K: STO-*n*G valence basis, CN'-shifted H⁰
/// (double-exponential CN), shell-resolved isotropic SCC, on-site
/// third-order, anisotropic electrostatics (charge–dipole, dipole–dipole,
/// charge–quadrupole) + dipole/quadrupole AXC on cumulative atomic
/// multipoles of every atom, screened repulsion and self-consistent D4
/// (C6 scaled by the SCC charges). AES and D4 enter the Fock as
/// \(\partial E/\partial P\), so the converged energy is stationary in
/// the density and the analytic gradient is its exact derivative
/// (Hellmann–Feynman + Pulay with frozen-\(P\) multipole chains). Parameters
/// are static in-tree tables. The SCC tolerance also bounds the change of the
/// atomic dipoles [e·Bohr] and quadrupoles [e·Bohr²]. Units: energy [eV], positions [Å], forces [eV/Å].
///
/// @code
///   cpu::semiempirical::GFN2 gfn2;
///   gfn2.calc_forces(frame);
///   eval.on(evaluate::Phase::evaluate).add(std::move(gfn2));
///   // FD Hessian of the analytic G: cpu::vib::Hessian + on(vib::Phase::force).
/// @endcode
class GFN2 : public cpu::Semiempirical, public cpu::QmEvaluator, public ATV::semiempirical::SccControls
{
  public:
    /// @brief GFN2-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless). The lowest
    ///        orbitals are paired, then multiplicity − 1 are singly occupied.
    /// @throws std::invalid_argument for a nonpositive multiplicity.
    explicit GFN2(int charge = 0, int multiplicity = 1);

    /// @brief Spin multiplicity of the common spatial orbitals.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    /// @brief Net molecular charge, which is subtracted from the valence
    ///        electron count.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    [[nodiscard]] std::string name() const override { return "gfn2"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

    /// @brief Last SCC residual (populations and multipoles).
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }

  private:
    struct SolveOut;
    struct Evaluation;
    SolveOut solve(const LaunchContext& ctx);

    linalg::RealMatrix inverse_cholesky_, orbitals_, reference_fock_;
    linalg::RealVector energies_;
    std::vector<double> off_diagonal_, reflectors_, work_;
    std::vector<int> iwork_;
    linalg::RealMatrix overlap_, core_, fock_, density_;
    struct Moments
    {
        std::vector<double> q;                 // physical charge [e]
        std::vector<std::array<double, 3>> mu; // [e·Bohr]
        std::vector<std::array<double, 6>> th; // packed [e·Bohr²]
    };
    Moments input_, output_;
    std::vector<std::array<double, 3>> dip_, vmu_;
    std::vector<std::array<double, 6>> quad_, vth_;
    std::vector<double> dn_in_, dn_, vsh_, vq_, dEdq_d4_, packed_;
    double scc_residual_ = 0;
    int charge_;
    int multiplicity_;
};

} // namespace ATV::cpu::semiempirical
