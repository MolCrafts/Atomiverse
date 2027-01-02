/// @file cpu/semiempirical/gfn1.h
/// @brief GFN1-xTB energy, analytic nuclear forces, and FD Hessian.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/frame_evaluation.h"
#include "atomiverse/cpu/semiempirical/alpb.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/gbsa.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief GFN1-xTB Helmholtz free energy and analytic nuclear forces.
///
/// First-generation Grimme extended tight-binding (Grimme, Bannwarth,
/// Shushkov, *J. Chem. Theory Comput.* **13**, 1989 (2017), DOI
/// 10.1021/acs.jctc.7b00118): EHT Hamiltonian on Stewart STO-nG overlap,
/// shell-resolved Klopman–Ohno SCC, on-site third-order \(\Gamma q^3\),
/// exponential pair repulsion, and D3(BJ) dispersion with the GFN1 damping
/// set. Hydrogen is double-ζ (1s+2s, 2s orthogonalized). Static tables in
/// `basis_data/gfn1_tables.h` cover H, B, C, N, O, F, Si, P, S, Cl, Br and I.
/// B and F each contribute four orbitals (2s, 2p).
/// Si, P, S and Cl each contribute nine orbitals (3s, 3p and five real 3d).
/// Br and I have the same shell order with principal numbers 4 and 5.
/// B, F, Si, Cl, Br and I require an isolated molecule in vacuum.
/// In a molecular driver, register a full NeighborList spanning the molecule.
/// Br or I with an N/O/P/S acceptor uses this list for the halogen-bond correction.
///
/// Closed-form \(F=-\nabla A\) (Hellmann–Feynman + Pulay, CN/shell-poly
/// chains, \(\partial\gamma/\partial R\), pair repulsion, D3). Shared orbitals
/// allow distinct spin populations. Energies and forces use the run units,
/// the entropy units of the Boltzmann constant.
///
/// @code
///   cpu::semiempirical::GFN1 gfn1;
///   gfn1.calc_forces(frame);
///   eval.on(evaluate::Phase::evaluate).add(std::move(gfn1));
///   // FD Hessian of the analytic G: cpu::vib::Hessian + on(vib::Phase::force).
/// @endcode
class GFN1 : public cpu::Semiempirical,
             public cpu::QmEvaluator,
             public cpu::NeighborConsumer,
             public ATV::semiempirical::SccControls
{
  public:
    /// @brief GFN1-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless). An open
    ///        shell conserves each spin separately.
    /// @param electronic_temperature Finite, nonnegative electronic temperature
    ///        [K]. An open shell uses the thermal constant of the reference
    ///        data, 3.166808578545117e-6 Eh/K.
    /// @param boundary Isolated cluster or neutral three-dimensional cell at Gamma.
    ///        Mounted lattice calculations require a full list covering 50 Bohr
    ///        and at least one image of every atom from every other atom.
    explicit GFN1(int charge = 0, int multiplicity = 1, double electronic_temperature = 0,
                  DftbBoundary boundary = DftbBoundary::cluster);

    /// @brief Boundary used for orbital, electrostatic and dispersion sums.
    /// @return Cluster or lattice.
    [[nodiscard]] DftbBoundary boundary() const { return boundary_; }

    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    void prepare_neighbor_cell(const Frame& frame) const override;
    [[nodiscard]] AccReal neighbor_cutoff() const override { return lattice_reach_; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;

    /// @brief Net molecular charge, which is subtracted from the valence
    ///        electron count.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }
    /// @brief Electronic temperature. At or below 0.1 K the filling is integer.
    /// @return Temperature [K].
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }

    /// @brief Couple the molecular dipole to a uniform field at the input origin.
    /// The energy includes the charge and atomic dipole contributions. A change clears the last results.
    /// @param field Finite Cartesian components [Eh/(e Bohr)]. Set all three to zero to disable.
    void set_electric_field(const std::array<double, 3>& field);
    /// @brief Converged molecular dipole about the input coordinate origin.
    /// @return Cartesian components (x, y, z) [e Bohr], including the atomic dipoles.
    /// @throws std::logic_error for a lattice or without an accepted molecular result.
    [[nodiscard]] std::array<double, 3> last_dipole() const;

    /// @brief Applied electric field.
    /// @return Cartesian components [Eh/(e Bohr)], initially zero.
    [[nodiscard]] const std::array<double, 3>& electric_field() const { return electric_field_; }

    [[nodiscard]] std::string name() const override { return "gfn1"; }

    /// @brief Mutually exclusive molecular solvent models.
    using Solvation = std::variant<GBSA, ALPB>;

    /// @brief Include the reaction field of CM5 charges in every SCC iteration.
    /// Both solvent fits cover H, C, N, O, P and S.
    /// @param model ALPB, named GBSA or nullopt for vacuum. Set before build.
    void set_solvation(std::optional<Solvation> model);
    /// @return Copy of the active fit or nullopt for vacuum.
    [[nodiscard]] std::optional<Solvation> solvation() const { return solvation_; }
    /// @brief Solvent free energy at the accepted density, including the fitted shift.
    /// @return Energy in Frame units, zero in vacuum, NaN before success.
    [[nodiscard]] double last_solvation_energy() const { return in_frame_units_(solvation_ev_); }

    /// @brief Evaluate analytic lattice stress including D3(BJ), preserving atomic forces.
    /// @param frame Periodic geometry in run units. Receives energy, charges and extensive virial.
    /// @return Compression-positive xx, yy, zz, xy, xz, yz tensor entries in Frame pressure units.
    std::array<double, 6> calc_stress(Frame& frame);
    [[nodiscard]] bool provides_system_stress() const override { return boundary_ == DftbBoundary::lattice; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override;
    void evaluate(const LaunchContext& qm_ctx) override;

    /// @brief Spatial eigenvalues of the accepted SCC Hamiltonian in ascending order.
    /// @return All levels [eV], including virtual and repeated levels, or an empty span
    ///         without a result. Valid until the next evaluation or SCC control change.
    [[nodiscard]] std::span<const double> last_orbital_energies() const { return orbital_energies_; }
    /// @brief Level spacing at the integer alpha electron count before thermal smearing.
    /// @return Gap [eV], or NaN without a result or when either frontier level is absent.
    [[nodiscard]] double last_homo_lumo_gap() const;
    /// @brief Spin-summed occupations in ascending orbital energy order.
    /// @return Electrons per orbital, with the same lifetime as last_orbital_energies().
    [[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }
    /// @brief Wiberg bond orders from the accepted total and spin densities.
    /// @return Dimensionless symmetric N by N matrix in row-major Frame order,
    ///         with zero diagonal. Empty whenever last_charges() is empty.
    ///         Valid until the next evaluation or change of settings.
    [[nodiscard]] std::span<const double> last_bond_orders() const { return bond_orders_; }
    /// @brief Accepted density trace.
    /// @return Tr(PS) [electrons].
    [[nodiscard]] double last_electron_count() const { return electron_count_; }
    /// @brief Electronic entropy.
    /// @return S/kB [dimensionless].
    [[nodiscard]] double last_entropy() const { return entropy_; }
    /// @brief Total energy before the electronic entropy correction.
    /// @return Internal energy in the units of last_energy(), which is the
    ///         Helmholtz free energy U − TS.
    [[nodiscard]] double last_internal_energy() const { return in_frame_units_(internal_energy_); }
    /// @brief Last SCC residual max|Δq_shell| [e].
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }

  private:
    [[nodiscard]] bool requires_stable_rows() const override { return true; }
    [[nodiscard]] std::optional<double> native_neighbor_cutoff_(Frame& frame) const override;
    void clear_results_() override;
    friend class cpu::internal::FrameEvaluation<GFN1>;
    void invalidate_results() noexcept override { clear_results_(); }
    void on_controls_changed_() override { clear_results_(); }

    std::optional<Solvation> solvation_;
    double solvation_ev_ = 0;

    struct Workspace;
    std::shared_ptr<Workspace> work_;
    std::vector<double> occupations_, orbital_energies_, bond_orders_;
    std::size_t n_alpha_ = 0;
    double electron_count_ = 0, entropy_ = 0, internal_energy_ = 0;
    double scc_residual_ = 0;
    int charge_;
    int multiplicity_;
    double electronic_temperature_;
    std::array<double, 3> electric_field_{};
    std::array<double, 3> dipole_{};
    DftbBoundary boundary_;
    mutable AccReal lattice_reach_ = 0.;
};

} // namespace ATV::cpu::semiempirical
