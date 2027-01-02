/// @file cpu/semiempirical/ipea.h
/// @brief IPEA-xTB energy, analytic nuclear forces, FD Hessian, and ΔSCC VIP/VEA (H/B/C/N/O/F/Si/P/S/Cl/Br/I).
#pragma once

#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/frame_evaluation.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief IPEA-xTB total energy, analytic nuclear forces, FD Hessian, and
///        vertical IP/EA for H/B/C/N/O/F/Si/P/S/Cl/Br/I.
///
/// Special-purpose GFN1 reparameterization for ionization potentials and
/// electron affinities (Ásgeirsson, Bauer, Grimme, *Chem. Sci.* **8**, 4879
/// (2017), DOI 10.1039/c7sc00601b): EHT + Klopman–Ohno SCC with
/// \(g_{\exp}=1\), atomic third-order \(-\Gamma X^3/3\) in excess population
/// \(X\), extra \((n+1)s\) functions on B/C/N/O/F, five real d functions on Si/P/S/Cl/Br/I,
/// exponential pair repulsion and D3(BJ) with the GFN1 damping set. Tables in
/// `basis_data/ipea_tables.h` give the parameters for each element.
/// The separate halogen-bond correction for Br or I with N, O, P or S is omitted.
///
/// Closed-form \(F=-\nabla E\) (Hellmann–Feynman + Pulay, CN/shell-poly
/// chains, \(\partial\gamma/\partial R\), pair repulsion, D3). The nuclear
/// Hessian is a 6N central FD of that analytic \(G\) via
/// `cpu::vib::Hessian`. Restricted open shells use a common spatial
/// spectrum and separate spin fillings at 300 K. Energies include electronic
/// entropy. Vertical IP/EA are fixed-geometry free energy differences
/// minus the calibration shift. Affinities retain their sign. The energy,
/// charges, forces and SCC diagnostics remain those of the parent. Units: energy
/// [eV], positions [Å], forces [eV/Å], Hessian [eV/Å²], IP/EA [eV].
///
/// @code
///   cpu::semiempirical::IPEA ipea;
///   ipea.calc_forces(frame);
/// @endcode
class IPEA : public cpu::Semiempirical,
             public cpu::QmEvaluator,
             public cpu::NeighborConsumer,
             public ATV::semiempirical::SccControls
{
  public:
    /// @brief IPEA-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1. Must match the valence count and orbital capacity.
    /// @throws std::invalid_argument for a nonpositive multiplicity.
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
    /// @param daughter_multiplicity Positive parent multiplicity ±1. Defaults to
    ///        the lower allowed spin (doublet for a singlet). Omit when disabled.
    void set_compute_vip(bool enabled, std::optional<int> daughter_multiplicity = std::nullopt);
    /// @brief Resolved multiplicity for ionization.
    /// @return Daughter 2S+1 or nullopt when disabled.
    [[nodiscard]] std::optional<int> vip_multiplicity() const { return vip_multiplicity_; }
    /// @brief Whether launches compute the vertical ionization potential.
    /// @return True when enabled.
    [[nodiscard]] bool compute_vip() const { return vip_multiplicity_.has_value(); }
    /// @brief Also solve the N+1 electron ion for the vertical electron
    ///        affinity, `E(N)-E(N+1)` minus `kIpeaShiftEv`.
    /// @param enabled Default off.
    /// @param daughter_multiplicity Positive parent multiplicity ±1. Defaults to
    ///        the lower allowed spin (doublet for a singlet). Omit when disabled.
    void set_compute_vea(bool enabled, std::optional<int> daughter_multiplicity = std::nullopt);
    /// @brief Resolved multiplicity for attachment.
    /// @return Daughter 2S+1 or nullopt when disabled.
    [[nodiscard]] std::optional<int> vea_multiplicity() const { return vea_multiplicity_; }
    /// @brief Whether launches compute the vertical electron affinity.
    /// @return True when enabled.
    [[nodiscard]] bool compute_vea() const { return vea_multiplicity_.has_value(); }

    [[nodiscard]] std::string name() const override { return "ipea"; }

    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return 0.; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override;
    void evaluate(const LaunchContext& qm_ctx) override;

    /// @brief Parent spatial levels in ascending order, including virtual orbitals.
    /// @return Energies [eV] until the next evaluation or SCC control change.
    ///         Empty before success, after failure or after a control change.
    [[nodiscard]] std::span<const double> last_orbital_energies() const;
    /// @brief Spin-summed parent occupations at 300 K in the same order.
    /// @return Electrons per spatial orbital [e], valid with last_orbital_energies().
    [[nodiscard]] std::span<const double> last_occupations() const;
    /// @brief Parent frontier spacing at the integer alpha count before smearing.
    /// @return Gap [eV], or NaN without an accepted spectrum or a virtual orbital.
    [[nodiscard]] double last_homo_lumo_gap() const;

    /// @brief Wiberg bond orders of the parent, including when computing vertical gaps.
    /// @return Dimensionless symmetric N by N matrix with zero diagonal, flattened in
    ///         Frame row order. Empty without a successful evaluation. Valid until rebuild or launch.
    [[nodiscard]] std::span<const double> last_bond_orders() const;
    /// @brief Parent molecular dipole about the input Cartesian origin.
    /// @return Cartesian x, y, z components [e·Bohr].
    /// @throws std::logic_error without a successful evaluation.
    [[nodiscard]] std::array<double, 3> last_dipole() const;

    /// @brief Last SCC residual max|Δq| [e].
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }
    /// @brief Last vertical IP in the units of last_energy() (NaN if
    ///        `compute_vip()` is false).
    [[nodiscard]] double last_vip() const { return in_frame_units_(vip_); }
    /// @brief Last vertical EA in the units of last_energy() (NaN if
    ///        `compute_vea()` is false).
    [[nodiscard]] double last_vea() const { return in_frame_units_(vea_); }

  private:
    friend class cpu::internal::FrameEvaluation<IPEA>;
    void invalidate_results() noexcept override { clear_results_(); }
    void clear_results_() noexcept override;
    void on_controls_changed_() override { clear_orbitals_(); }
    void clear_orbitals_() noexcept;

    [[nodiscard]] bool requires_stable_rows() const override { return true; }
    [[nodiscard]] std::optional<double> native_neighbor_cutoff_(Frame& frame) const override;
    void launch_native_(const LaunchContext& ctx);
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
    double scc_residual_ = 0;
    double vip_ = std::numeric_limits<double>::quiet_NaN();
    double vea_ = std::numeric_limits<double>::quiet_NaN();
    int charge_;
    int multiplicity_;
    std::optional<int> vip_multiplicity_;
    std::optional<int> vea_multiplicity_;
};

} // namespace ATV::cpu::semiempirical
