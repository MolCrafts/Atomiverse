/// @file cpu/semiempirical/gfn2.h
/// @brief GFN2-xTB energy, analytic nuclear forces, and FD Hessian (H/C/N/O/F/P/S).
#pragma once

#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/alpb.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief Aqueous CPCM-X solvation at 298.15 K, with 1 M gas and solution standard states.
class CPCMX
{
  public:
    /// @brief Select a solvent from the CPCM-X parameter table.
    /// @param solvent Water (water or h2o).
    /// @throws std::invalid_argument for an unavailable solvent.
    explicit CPCMX(std::string_view solvent);

    /// @brief Name in the solvent database.
    /// @return Canonical solvent name.
    [[nodiscard]] std::string_view solvent() const { return "water"; }
    bool operator==(const CPCMX&) const = default;
};

/// @brief GFN2-xTB energy and analytic nuclear forces for H/C/N/O/F/P/S
///        (Bannwarth, Ehlert, Grimme, JCTC 2019).
///
/// Molecular Helmholtz free energy with Fermi occupations (integer at 0 K): STO-*n*G valence basis, CN'-shifted H⁰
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
class GFN2 : public cpu::Semiempirical,
             public cpu::QmEvaluator,
             public cpu::NeighborConsumer,
             public ATV::semiempirical::SccControls
{
  public:
    /// @brief GFN2-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless). The alpha and beta
    ///        populations differ by multiplicity − 1.
    /// @param boundary Isolated cluster or neutral three-dimensional singlet lattice at Gamma.
    /// @param spin_scale Finite, dimensionless shell spin coupling. Zero shares spatial orbitals.
    /// @param electronic_temperature Electronic temperature [K]. Above 0.1 K, use
    ///        Fermi filling at fixed alpha and beta counts on shared molecular orbitals.
    /// @throws std::invalid_argument for negative or nonfinite temperature, unsupported
    ///         thermal filling, invalid multiplicity or scale, or a lattice
    ///         with charge, unpaired electrons or nonzero spin coupling.
    explicit GFN2(int charge = 0, int multiplicity = 1, DftbBoundary boundary = DftbBoundary::cluster,
                  double spin_scale = 0., double electronic_temperature = 0.);

    /// @brief Temperature for electronic occupations.
    /// @return Temperature [K].
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }

    /// @brief Accepted SCC eigenvalues in ascending order, including virtual levels.
    /// @return Spatial levels [eV] (alpha for separate spin channels), empty without a result.
    ///         Valid until the next evaluation or change of settings.
    [[nodiscard]] std::span<const double> last_orbital_energies() const { return orbital_energies_; }

    /// @brief Level spacing at the integer alpha electron count before thermal smearing.
    /// @return Gap [eV], or NaN without a result or when either frontier level is absent.
    [[nodiscard]] double last_homo_lumo_gap() const;

    /// @brief Spin-summed occupations, by level index within each spin channel.
    /// @return Electrons per orbital [e], empty without a result.
    [[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }

    /// @brief Alpha occupations in order of increasing orbital energy.
    /// @return Electrons per orbital [e], empty without a result.
    [[nodiscard]] std::span<const double> last_alpha_occupations() const { return alpha_occupations_; }

    /// @brief Beta occupations in order of increasing orbital energy.
    /// @return Electrons per orbital [e], empty without a result.
    [[nodiscard]] std::span<const double> last_beta_occupations() const { return beta_occupations_; }

    /// @brief Integrated orbital occupations.
    /// @return Electron count [e].
    [[nodiscard]] double last_electron_count() const;

    /// @brief Electronic entropy at fixed electron count.
    /// @return Entropy in units of the Boltzmann constant.
    [[nodiscard]] double last_entropy() const { return entropy_; }

    /// @brief Total energy before subtracting the electronic entropy term.
    /// @return Internal energy in the Frame units of last_energy().
    [[nodiscard]] double last_internal_energy() const { return in_frame_units_(internal_energy_); }

    /// @brief Replace the collinear spin interaction without changing the multiplicity.
    /// @param scale Finite, dimensionless multiplier of the shell spin constants.
    ///        One gives the full interaction. Zero restores shared spatial orbitals.
    /// @throws std::invalid_argument for a nonfinite scale or nonzero coupling on a lattice or with Fermi filling.
    /// @throws std::logic_error if switching orbital layouts between build and destroy.
    void set_spin_polarization(double scale);

    /// @brief Scale of the collinear spin interaction on isolated molecules.
    /// @return Dimensionless multiplier of the shell spin constants.
    [[nodiscard]] double spin_scale() const { return spin_scale_; }

    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    /// @brief Boundary treatment of the Hamiltonian.
    /// @return Cluster or lattice.
    [[nodiscard]] DftbBoundary boundary() const { return boundary_; }

    /// @brief Molecular solvent model.
    using Solvation = std::variant<GBSA, ALPB, CPCMX>;

    /// @brief Replace the molecular solvent before build.
    /// @param model ALPB or fitted GBSA for energies and forces, CPCM-X for energies
    ///        with integer occupations, or std::nullopt for vacuum.
    void set_solvation(std::optional<Solvation> model);
    /// @return Current solvent model or nullopt for vacuum.
    [[nodiscard]] const std::optional<Solvation>& solvation() const { return solvation_; }
    /// @brief ALPB or GBSA free energy at the accepted density including the fitted shift,
    ///        or CPCM-X solution minus gas free energy at 298.15 K.
    /// @return Energy in Frame units, zero in vacuum, NaN before success.
    [[nodiscard]] double last_solvation_energy() const
    {
        return uses_cpcmx_() ? last_energy() - last_gas_energy() : in_frame_units_(solvation_ev_);
    }
    /// @brief The isolated molecule at the same geometry.
    /// @return Gas energy in Frame energy units, or NaN without a successful CPCM-X result.
    [[nodiscard]] double last_gas_energy() const { return in_frame_units_(gas_ev_); }
    /// @brief The self-consistent conductor calculation, including the cavity term.
    /// @return Screened energy in Frame energy units, or NaN without a successful CPCM-X result.
    [[nodiscard]] double last_screened_energy() const { return in_frame_units_(screened_ev_); }
    [[nodiscard]] bool provides_force() const override { return !uses_cpcmx_(); }

    using Semiempirical::calc_energy;
    ATV::electronic::EnergyResult calc_energy(Frame& frame) override;
    void calc_forces(Frame& frame) override;

    /// @brief Evaluate the periodic virial, preserving the input forces.
    /// @param frame Geometry in run units. Receives energy, charges and extensive virial.
    /// @return Compression-positive tensor stress in Frame pressure units, xx, yy, zz, xy, xz, yz.
    std::array<double, 6> calc_stress(Frame& frame);
    [[nodiscard]] bool provides_system_stress() const override { return boundary_ == DftbBoundary::lattice; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override
    {
        return provides_system_stress() || solvation_ ? this : nullptr;
    }
    // Plan compilation precedes the Frame. Require a full list and check
    // its physical coverage when the length unit is known.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;

    /// @brief Net molecular charge, which is subtracted from the valence
    ///        electron count.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Replace the static electric field relative to the input coordinate origin.
    /// @param field Finite Cartesian components [Eh/(e·Bohr)]. Zero removes the field.
    /// @throws std::invalid_argument for nonfinite components or a nonzero field on a lattice.
    void set_electric_field(const std::array<double, 3>& field);

    /// @brief Uniform electric field in the laboratory frame.
    /// @return Cartesian components [Eh/(e·Bohr)], initially zero.
    [[nodiscard]] const std::array<double, 3>& electric_field() const { return electric_field_; }

    [[nodiscard]] std::string name() const override { return "gfn2"; }

    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

    /// @brief Molecular dipole about the input Cartesian origin, including atomic dipoles.
    /// @return Cartesian x, y, z components [e·Bohr].
    /// @throws std::logic_error without a converged cluster evaluation.
    [[nodiscard]] std::array<double, 3> last_dipole() const;

    /// @brief Traceless molecular quadrupole about the input Cartesian origin.
    /// Includes local dipoles and quadrupoles in the Buckingham convention
    /// (3 r_i r_j - r² delta_ij)/2 per unit charge.
    /// @return Packed xx, xy, yy, xz, yz, zz components [e·Bohr²].
    /// @throws std::logic_error without a converged cluster evaluation.
    [[nodiscard]] std::array<double, 6> last_quadrupole() const;

    /// @brief Last SCC residual (populations and multipoles).
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }

    /// @brief Wiberg bond orders from the last converged orbitals and overlap.
    /// @return Dimensionless symmetric matrix in Frame order, flattened by row,
    ///         with zero diagonal. Empty before success, after a failed solve or
    ///         after changing the spin coupling, electric field, solvent or SCC controls.
    [[nodiscard]] std::vector<double> last_bond_orders() const;

  private:
    void clear_results_() override;
    void on_controls_changed_() override { clear_results_(); }
    [[nodiscard]] std::optional<double> native_neighbor_cutoff_() const override;
    void prepare_cutoff_(const Frame& frame);
    [[nodiscard]] bool uses_cpcmx_() const { return solvation_ && std::holds_alternative<CPCMX>(*solvation_); }
    std::optional<double> reach_;
    std::optional<Solvation> solvation_;
    double solvation_ev_ = 0;
    double gas_ev_ = std::numeric_limits<double>::quiet_NaN();
    double screened_ev_ = std::numeric_limits<double>::quiet_NaN();
    struct SolveOut;
    struct Evaluation;
    std::shared_ptr<Evaluation> evaluation_;

    linalg::RealMatrix cholesky_;
    std::vector<double> off_diagonal_, reflectors_, work_;
    std::vector<int> iwork_;
    linalg::RealMatrix overlap_, core_, density_;
    // Retain the orbitals across destroy() for on-demand density projections.
    linalg::RealMatrix alpha_, beta_;
    std::vector<int> ao_atom_;
    int n_paired_ = 0, n_occ_ = 0;
    struct Moments
    {
        std::vector<double> q;                 // physical charge [e]
        std::vector<std::array<double, 3>> mu; // [e·Bohr]
        std::vector<std::array<double, 6>> th; // packed [e·Bohr²]
    };
    Moments input_, output_;
    void require_molecular_moments_() const;
    std::array<double, 3> molecular_dipole_{};
    std::array<double, 6> molecular_quadrupole_{};
    std::vector<std::array<double, 3>> dip_, vmu_;
    std::vector<std::array<double, 6>> quad_, vth_;
    std::vector<double> dn_in_, dn_, vsh_, vq_, dEdq_d4_, packed_;
    double scc_residual_ = 0;
    int charge_;
    int multiplicity_;
    DftbBoundary boundary_;
    double spin_scale_;
    double electronic_temperature_;
    std::vector<double> orbital_energies_;
    std::vector<double> occupations_, alpha_occupations_, beta_occupations_;
    double entropy_ = 0, internal_energy_ = 0;
    std::array<double, 3> electric_field_{};
};

} // namespace ATV::cpu::semiempirical
