/// @file cpu/semiempirical/ipea.h
/// @brief IPEA-xTB energy, analytic nuclear forces, FD Hessian, and ΔSCC VIP/VEA (organic H/C/N/O, CPU).
#pragma once

#include <memory>
#include <string>

#include "atomiverse/cpu/component/qm_engine.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV {
namespace cpu {
namespace semiempirical {

/// @brief IPEA-xTB total energy, analytic nuclear forces, FD Hessian, and
///        vertical IP/EA for H/C/N/O.
///
/// Each launch replaces kAtom_charge with ground-state Mulliken charges
/// in elementary charges, including when vertical IP or EA is requested.
///
/// Special-purpose GFN1 reparametrization for ionization potentials and
/// electron affinities (Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879
/// (2017), DOI 10.1039/c7sc00601b): EHT + Klopman–Ohno SCC with
/// \(g_{\exp}=1\), atomic third-order \(-\Gamma X^3/3\) in excess population
/// \(X\), extra \((n+1)s\) functions on C/N/O, exponential pair repulsion,
/// and D3(BJ) with the GFN1 damping set. Static tables in
/// `basis_data/ipea_tables.h` cover Z = 1, 6, 7, 8 only.
///
/// Closed-form \(F=-\nabla E\) (Hellmann–Feynman + Pulay, CN/shell-poly
/// chains, \(\partial\gamma/\partial R\), pair repulsion, D3). The nuclear
/// Hessian is a 6N central FD of that analytic \(G\) via `cpu::vib::Hessian`
/// (`with_forces = true`). N-electron ground state is closed shell only.
/// Vertical IP/EA (`compute_vip` / `compute_vea`) are xtb `--vip`/`--vea`
/// ΔSCC at charge ±1 with degenerate-shell occupations (xtb 300 K Fermi
/// on a Td-degenerate t2) minus `kIpeaShiftEv`.
/// Units on the public surface: energy [eV], positions [Å], forces [eV/Å],
/// Hessian [eV/Å²], IP/EA [eV].
///
/// Oracle records for energies, forces, Hessian and ΔSCC IP/EA are in
/// `regressions/semiempirical/ipea-xtb/` (xtb 6.7.1 and 6.8.0).
///
/// @code
///   cpu::semiempirical::IPEA ipea;
///   ipea.with_forces = true;
///   cpu::single_point(frame, ipea);
/// @endcode
class IPEA : public cpu::Semiempirical, public cpu::QmEngine {
  public:
    /// @brief SCC residual tolerance on max |Δq| over shells [e].
    /// The energy change must also fall below 1e-8 Hartree.
    double scc_tol = 1e-8;
    /// @brief Maximum SCC iterations (dimensionless). Exhausting it throws.
    int max_scc = 250;
    /// @brief Anderson charge-mixing relaxation β ∈ (0,1] (dimensionless).
    double mix_beta = 0.4;
    /// @brief Net molecular charge [e] (subtracted from valence electron count).
    const int charge;
    /// @brief Spin multiplicity 2S+1. Only 1 (closed shell) is supported.
    const int multiplicity;
    /// @brief When true, write analytic forces F=−∇E [eV/Å] on launch.
    bool with_forces = false;
    /// @brief When true, run the N−1 electron SCC and store IP_v [eV]
    ///        (`E(N-1)-E(N)` minus `kIpeaShiftEv`; xtb `--vip`).
    bool compute_vip = false;
    /// @brief When true, run the N+1 electron SCC and store EA_v [eV]
    ///        (`E(N)-E(N+1)` minus `kIpeaShiftEv`; xtb `--vea`).
    bool compute_vea = false;

    /// @brief IPEA-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless).
    explicit IPEA(int charge = 0, int multiplicity = 1);
    ~IPEA() override;
    IPEA(const IPEA&);
    IPEA(IPEA&&) noexcept;

    std::string name() const override { return "ipea"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    std::string qm_engine_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

    /// @brief Last total energy E_EHT+γ+Γ+rep+D3 [eV].
    double last_energy() const { return energy_; }
    /// @brief Last SCC residual max|Δq| [e].
    double last_scc_residual() const { return scc_residual_; }
    /// @brief SCC iterations of the last N-electron solve.
    int last_scc_iterations() const { return scc_iterations_; }
    /// @brief Last vertical IP [eV] (0 if `compute_vip` was false).
    double last_vip() const { return vip_; }
    /// @brief Last vertical EA [eV] (0 if `compute_vea` was false).
    double last_vea() const { return vea_; }

  private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
    double energy_ = 0;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
    double vip_ = 0;
    double vea_ = 0;
};

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
