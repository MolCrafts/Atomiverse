/// @file cpu/semiempirical/ipea.h
/// @brief IPEA-xTB energy, analytic nuclear forces, FD Hessian, and ΔSCC VIP/VEA (organic H/C/N/O, CPU).
#pragma once

#include <memory>
#include <string>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief IPEA-xTB total energy, analytic nuclear forces, FD Hessian, and
///        vertical IP/EA for H/C/N/O.
///
/// Special-purpose GFN1 reparameterization for ionization potentials and
/// electron affinities (Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879
/// (2017), DOI 10.1039/c7sc00601b): EHT + Klopman–Ohno SCC with
/// \(g_{\exp}=1\), atomic third-order \(-\Gamma X^3/3\) in excess population
/// \(X\), extra \((n+1)s\) functions on C/N/O, exponential pair repulsion,
/// and D3(BJ) with the GFN1 damping set. Static tables in
/// `basis_data/ipea_tables.h` cover Z = 1, 6, 7, 8 only.
///
/// Closed-form \(F=-\nabla E\) (Hellmann–Feynman + Pulay, CN/shell-poly
/// chains, \(\partial\gamma/\partial R\), pair repulsion, D3). The nuclear
/// Hessian is a 6N central FD of that analytic \(G\) via
/// `cpu::vib::Hessian`. N-electron ground state is closed shell only.
/// Vertical IP/EA (`set_compute_vip` / `set_compute_vea`) are ΔSCC energies at charge
/// ±1 with degenerate-shell occupations (300 K Fermi occupation on a
/// Td-degenerate t2) minus `kIpeaShiftEv`. Units on the public surface: energy
/// [eV], positions [Å], forces [eV/Å], Hessian [eV/Å²], IP/EA [eV].
///
/// @code
///   cpu::semiempirical::IPEA ipea;
///   ipea.calc_forces(frame);
/// @endcode
class IPEA : public cpu::Semiempirical, public cpu::QmEvaluator, public ATV::semiempirical::SccControls
{
  public:
    /// @brief IPEA-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1. Only 1 (closed shell) is supported.
    /// @throws std::invalid_argument for another multiplicity.
    explicit IPEA(int charge = 0, int multiplicity = 1);
    ~IPEA() override;
    /// @brief Copy the method with its retained workspace.
    /// @param other Source method.
    IPEA(const IPEA& other);
    /// @brief Transfer the method and its retained workspace.
    /// @param other Source method.
    IPEA(IPEA&& other) noexcept;
    IPEA& operator=(const IPEA&) = delete;
    IPEA& operator=(IPEA&&) = delete;

    /// @brief Net molecular charge, which is subtracted from the valence
    ///        electron count.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    /// @brief Also solve the N−1 electron ion for the vertical ionization
    ///        potential, `E(N-1)-E(N)` minus `kIpeaShiftEv`.
    /// @param enabled Default off.
    void set_compute_vip(bool enabled) { compute_vip_ = enabled; }
    /// @brief Whether launches compute the vertical ionization potential.
    /// @return True when enabled.
    [[nodiscard]] bool compute_vip() const { return compute_vip_; }
    /// @brief Also solve the N+1 electron ion for the vertical electron
    ///        affinity, `E(N)-E(N+1)` minus `kIpeaShiftEv`.
    /// @param enabled Default off.
    void set_compute_vea(bool enabled) { compute_vea_ = enabled; }
    /// @brief Whether launches compute the vertical electron affinity.
    /// @return True when enabled.
    [[nodiscard]] bool compute_vea() const { return compute_vea_; }

    [[nodiscard]] std::string name() const override { return "ipea"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

    /// @brief Last SCC residual max|Δq| [e].
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }
    /// @brief SCC iterations of the last N-electron solve.
    [[nodiscard]] int last_scc_iterations() const { return scc_iterations_; }
    /// @brief Last vertical IP in the units of last_energy() (NaN if
    ///        `compute_vip()` is false).
    [[nodiscard]] double last_vip() const { return in_frame_units_(vip_); }
    /// @brief Last vertical EA in the units of last_energy() (NaN if
    ///        `compute_vea()` is false).
    [[nodiscard]] double last_vea() const { return in_frame_units_(vea_); }

  private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
    double vip_ = 0;
    double vea_ = 0;
    int charge_;
    int multiplicity_;
    bool compute_vip_ = false;
    bool compute_vea_ = false;
};

} // namespace ATV::cpu::semiempirical
