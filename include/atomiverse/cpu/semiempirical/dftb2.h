/// @file cpu/semiempirical/dftb2.h
/// @brief SCC-DFTB2 multi-element method (static or imported SK tables).
#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/frame_evaluation.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb_boundary.h"
#include "atomiverse/cpu/semiempirical/dftb_dispersion.h"
#include "atomiverse/cpu/semiempirical/dftb_onsite.h"
#include "atomiverse/cpu/semiempirical/dftb_sk_set.h"
#include "atomiverse/cpu/semiempirical/gbsa.h"
#include "atomiverse/cpu/semiempirical/slater_koster_set.h"
#include "atomiverse/cpu/semiempirical/td_dftb2.h"
#include "atomiverse/electronic/k_points.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

namespace internal
{
struct Dftb2PredictorProbe;
} // namespace internal

inline bool operator==(const std::variant<DftbSkSet, SlaterKosterSet>& set, DftbSkSet builtin)
{
    const auto* value = std::get_if<DftbSkSet>(&set);
    return value != nullptr && *value == builtin;
}

/// @brief SCC-DFTB2 energy (+ optional D3 or D4 dispersion, nuclear forces, cell
///        stress) for H/C/N/O and molecular mio P/S.
///
/// Self-consistent-charge DFTB2 (Elstner et al., Phys. Rev. B **58**, 7260
/// (1998), DOI 10.1103/PhysRevB.58.7260) with optional **collinear** spin
/// polarization (Köhler spin channel): dual α/β Fock matrices, Mulliken Δq and
/// spin population m = Nα−Nβ.
///
/// In cluster mode a driver must register a full NeighborList spanning all
/// atoms, including distant charge pairs. Standalone calls build their own list.
///
/// - `DftbSkSet::MioSketch`: full mio-1-1 H/C/N/O SK + repulsive
///   (`basis_data/dftb_mio_sk_tables.h`).
///   For a cluster with atomic SCC and atomic spin, P and S add a full
///   s/p/d basis. Use a full NeighborList spanning the molecule when mounted.
///   On-site corrections, orbital FLL and TD response require the s/p basis.
///   **Γ-point PBC** (`DftbBoundary::lattice`): lattice-summed H⁰/S and
///   repulsive within the SK cutoffs, and an **Ewald-summed** γ, since the 1/R
///   half of the SCC kernel is only conditionally convergent. Use
///   `DftbBoundary::cluster` for an isolated molecule.
///   **k-mesh beyond Γ** (`set_k_points`): Bloch-phased complex
///   \(H^0(\mathbf{k})\), \(S(\mathbf{k})\) and k-weighted SCC energy; the
///   default `{1,1,1}` uses the real Γ solver. Forces and stress contract the
///   image-resolved densities
///   \(\tilde P(\mathbf T)=\sum_k w_k\,\mathrm{Re}[P(k)e^{-2\pi i\kappa\cdot n}]\)
///   (and the energy-weighted \(\tilde W\)) over the lattice images of the
///   energy. Collinear open shells are supported.
///   Nuclear forces are analytic for closed and collinear open shells
///   (HF + Pulay + SCC γ + repulsive; spin shifts on ∂S). The analytic
///   intensive cell stress is `last_stress()` [eV/Å³], with the extensive
///   virial on `kStress` [eV]: the pair virial of the same image bond terms.
/// - `SlaterKosterSet(directory)`: simple-format A-B.skf files with repulsive
///   splines for closed-shell clusters. The atomic SCC kernel uses Us [Ha].
///   Standalone calls construct a full list. In a driver register a full
///   NeighborList spanning the entire molecule, including distant charges.
///   For optional D4, supply s8, a1 and a2 for this parameter set.
/// - `DftbSkSet::ThreeOb`: `basis_data/dftb_3ob_tables.h` 3ob-3-1 radial H/S +
///   repulsive (Gaus et al., JCTC 2013; organic CHNO). Neutral or ionic clusters
///   support collinear spin at zero and positive temperatures. Periodic cells
///   must be neutral and closed-shell. They support k meshes beyond Γ, sum the
///   undamped second-order charge interaction by Ewald and include self-images
///   in the analytic cell stress. An attached run needs a full NeighborList
///   covering neighbor_cutoff(). For clusters it must include
///   every owned atom pair because the charge interaction has no cutoff.
///
/// For a cluster, `set_dispersion(DftbD4{})` adds the D4 energy, analytic
/// forces (including charge response) and virial after SCC. The Mulliken
/// charges are unchanged. A mounted calculation needs a full NeighborList
/// spanning the molecule. Standalone calls provide it automatically.
///
/// Optional **Grimme DFT-D3(BJ)** (`set_dispersion`) is a geometry-only additive
/// correction using in-tree Grimme tables and the published DFTB3-D3(BJ)
/// damping set (s6, s8, a1, a2). It is added on top of **either** SK
/// path, with its own analytic gradient and (when requested) image-aware virial
/// stress, so \(F = -\nabla E\) and
/// \(\sigma = -(1/\Omega)\partial E/\partial\varepsilon\) hold for the total.
/// Three-body ATM is opt-in through `DftbD3::three_body`. By default
/// the sum covers the isolated cluster; `DftbD3::periodic` sums the images of a
/// fully periodic cell. Mounted periodic D3 requires a full neighbor list.
///
/// Open shell uses `charge` and `multiplicity` to set nα, nβ. Units: energy
/// [eV], positions [Å], forces [eV/Å], stress [eV/Å³] Voigt
/// `(xx,yy,zz,xy,xz,yz)` with mechanical convention
/// \(\sigma=-(1/\Omega)\partial E/\partial\varepsilon\).
///
/// Molecule, open shell, dispersion, forces + stress:
/// @code
///   cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
///                                  cpu::semiempirical::DftbBoundary::cluster,
///                                  /*charge=*/0, /*multiplicity=*/3}; // O2 triplet
///   dftb.set_spin(basis_data::kDftbSpinConstantsPbeHa);
///   dftb.set_dispersion(cpu::semiempirical::DftbD3{});
///   eval.on(evaluate::Phase::evaluate).add(std::move(dftb));
/// @endcode
///
/// Periodic cell sampled beyond Γ — energy + analytic forces + analytic stress:
/// @code
///   cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch};
///   dftb.set_k_points({.mesh = {4, 1, 1}});
///   eval.on(evaluate::Phase::evaluate).add(std::move(dftb));
/// @endcode
///
/// `cpu::Semiempirical` (the Component identity) must be the FIRST base: the Python binding upcasts
/// without a pointer adjustment, so the `Component` subobject must sit at offset zero.
///
/// The SCC tolerance bounds the change in every active charge site, spin
/// and independent on-site population matrix element [e]. The default cap
/// is 50 iterations and the default mixing fraction β is 0.3. Hydrogen-bonded
/// systems can fail to converge for β ≳ 0.7.
class DFTB2 : public cpu::Semiempirical,
              public cpu::Driver<ATV::scc::Phase>,
              public cpu::QmEvaluator,
              public cpu::NeighborConsumer,
              public ATV::semiempirical::SccControls
{
  public:
    /// @brief Declare nuclear forces for both the Driver and Component protocols.
    /// @return True, including analytic forces for molecular LC-DFTB.
    bool provides_force() const override { return true; }
    /// @brief Declare the cell virial supplied by the configured Hamiltonian.
    /// @return False for LC. Stress requires a Γ lattice for on-site corrections and any lattice for equal-filling +U.
    bool provides_system_stress() const override;

    /// @brief Every cluster needs a full molecular list.
    ///        This includes open-shell 3ob clusters and open-shell mio clusters with on-site corrections.
    ///        All atoms must be local. Images of one partner count only once.
    ///        Image flags restore continuous positions for molecular distances.
    ///        Periodic 3ob, mio on-site and periodic D3 use full image rows.
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override
    {
        return boundary_ == DftbBoundary::cluster || neighbor_cutoff() > 0 ? this : nullptr;
    }
    /// @return Maximum range of interactions requiring periodic image rows [Å].
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    /// @return Both orientations of each image bond.
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @return Image coordinates, plus stable identity for periodic SCC image rows.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;

    /// @brief SCC-DFTB2.
    /// @param sk_set Built-in set or imported SKF tables for closed-shell clusters.
    ///        ThreeOb covers neutral and ionic
    ///        molecules and neutral closed-shell lattices.
    /// @param boundary Cluster or lattice Hamiltonian. A Frame always carries
    ///        a Box, so the box alone cannot say whether the caller means a
    ///        crystal or a molecule in a large empty cell. A declared cell
    ///        counts as a lattice; an isolated molecule must say `cluster`.
    /// @param charge Net molecular charge [e]. Positive values remove electrons.
    ///        Both spin populations must be integral and fit the basis.
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless), >= 1.
    /// @param electronic_temperature Fermi temperature [K], finite and >= 0.
    ///        Molecular mio and 3ob use separate chemical potentials at fixed alpha
    ///        and beta counts for open shells. Periodic mio and ThreeOb at positive
    ///        temperature require a closed shell and share one chemical
    ///        potential across the mesh at fixed electron count.
    /// @throws std::invalid_argument for a value out of range or a combination
    ///         that has no implementation.
    explicit DFTB2(const std::variant<DftbSkSet, SlaterKosterSet>& sk_set,
                   DftbBoundary boundary = DftbBoundary::lattice, int charge = 0, int multiplicity = 1,
                   double electronic_temperature = 0);

    /// @brief Slater–Koster parameter set.
    /// @return Set given at construction.
    [[nodiscard]] std::variant<DftbSkSet, SlaterKosterSet> sk_set() const { return sk_set_; }
    /// @brief Boundary of the Hamiltonian and its SCC kernel.
    /// @return Cluster or lattice.
    [[nodiscard]] DftbBoundary boundary() const { return boundary_; }
    /// @brief Net molecular charge.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }
    /// @brief Electronic temperature.
    /// @return Temperature [K].
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }

    /// @brief Couple a uniform static field to the molecular Mulliken dipole during SCC.
    /// The potential is zero at the Cartesian origin. Translating an ion of charge Q
    /// by d changes its energy by -Q E.d. A zero vector switches the field off.
    /// @param field Cartesian components [V/Å], independent of Frame units.
    /// @throws std::invalid_argument for nonfinite components or a nonzero lattice field.
    void set_electric_field(const std::array<double, 3>& field);
    /// @brief Static field applied to the molecule.
    /// @return Cartesian components [V/Å], zero by default.
    [[nodiscard]] const std::array<double, 3>& electric_field() const { return electric_field_; }

    /// @brief Add fixed electron potential energies to molecular SCC, independently of the uniform field.
    /// Use current Frame row order and resample after moving or reordering atoms. Negative values attract electrons.
    /// @param potential One value per atom [eV], or std::nullopt to clear both arrays.
    /// @param gradient Cartesian derivatives [eV/Å], required for forces and stress. Omit for energy only.
    /// @throws std::invalid_argument for empty, mismatched or nonfinite samples, lattice or LC coupling.
    void set_external_potential(std::optional<std::vector<StorageReal>> potential,
                                std::optional<std::vector<std::array<StorageReal, 3>>> gradient = std::nullopt);
    /// @brief Fixed electron potential energies in Frame row order.
    /// @return Samples [eV], empty optional when disabled.
    [[nodiscard]] const std::optional<std::vector<StorageReal>>& external_potential() const
    {
        return external_potential_;
    }
    /// @brief Spatial derivatives of the sampled potential.
    /// @return Cartesian rows [eV/Å], empty optional when omitted.
    [[nodiscard]] const std::optional<std::vector<std::array<StorageReal, 3>>>& external_potential_gradient() const
    {
        return external_potential_gradient_;
    }

    /// @brief Embed a molecule in fixed point charges, excluding interactions between the sites.
    /// @param positions Cartesian positions [Å], independent of Frame units.
    /// @param charges Signed charges [e], one per position. Pass two empty arrays to clear.
    /// @throws std::invalid_argument for inconsistent or nonfinite data, duplicate sites or nonmolecular use.
    void set_point_charges(std::vector<std::array<StorageReal, 3>> positions, std::vector<StorageReal> charges);
    /// @brief Positions of the external sites.
    /// @return Cartesian rows [Å] in input order.
    [[nodiscard]] const auto& point_charge_positions() const { return point_charge_positions_; }
    /// @brief Signed external charges.
    /// @return Charges [e] in input order.
    [[nodiscard]] const auto& point_charges() const { return point_charges_; }
    /// @brief Force exerted by the molecule on each point charge.
    /// @return Cartesian rows in Frame force units (default eV/Å), empty without a current force result.
    [[nodiscard]] const auto& last_point_charge_forces() const { return point_charge_forces_; }

    /// @brief Set the Ewald sum of the periodic \(\gamma\). A cluster has none.
    ///
    /// The energy does not depend on the cutoff, which only moves work between
    /// real and reciprocal space through
    /// \(\alpha=(1.35-0.15\ln\varepsilon)/r_c\).
    /// @param cutoff Real-space cutoff [Å], finite and > 0. Default 10.
    /// @param accuracy Relative accuracy \(\varepsilon\) in (0, 1).
    /// @throws std::invalid_argument for a value out of range.
    void set_ewald(double cutoff, double accuracy = 1e-8);
    /// @brief Real-space Ewald cutoff.
    /// @return Cutoff [Å].
    [[nodiscard]] double ewald_cutoff() const { return ewald_cutoff_; }
    /// @brief Relative Ewald accuracy.
    /// @return Accuracy (dimensionless).
    [[nodiscard]] double ewald_accuracy() const { return ewald_accuracy_; }

    /// @brief Differentiate accepted molecular Mulliken charges (negative for electron excess).
    /// For gapped closed shells with atomic SCC at 0 K. Includes fixed fields and sampled
    /// potentials with gradients. Excludes point charges, orbital corrections, range separation and solvation.
    /// @param atoms Distinct zero-based Frame rows to displace, or nullopt for all rows.
    /// @return Flat row-major [selected atom, Cartesian axis, charge atom] tensor [e/Å].
    /// @throws std::invalid_argument for an empty, repeated or out-of-range selection or unsupported settings.
    /// @throws std::logic_error without a converged molecular reference.
    [[nodiscard]] std::vector<double> charge_derivatives(
        std::optional<std::span<const int>> atoms = std::nullopt) const;

    /// @brief Eigenvalues at fixed density after a standalone periodic evaluation.
    /// @param path Nonempty list of finite triples in fractional reciprocal coordinates.
    /// @return Flat array in Frame energy units (default eV), point first, then spin
    ///         (one channel or alpha followed by beta), then ascending band. No Fermi shift.
    /// @throws std::invalid_argument with an on-site correction.
    /// @throws std::logic_error without a converged lattice reference.
    [[nodiscard]] std::vector<double> bands(std::span<const std::array<double, 3>> path) const;

    /// @brief Select one dispersion correction, replacing any previous choice.
    using Dispersion = std::variant<DftbD3, DftbD4>;
    /// @brief D4 requires the cluster boundary and uses the SK-specific fit by default.
    /// @param correction D3 or D4 parameters; std::nullopt for no dispersion,
    ///        which is the default.
    /// @throws std::invalid_argument for a non-positive cutoff, a non-finite
    ///         damping value, or a periodic sum with Fermi filling.
    void set_dispersion(std::optional<Dispersion> correction);
    /// @brief Dispersion correction.
    /// @return Its parameters; empty without one.
    [[nodiscard]] const std::optional<Dispersion>& dispersion() const { return dispersion_; }

    /// @brief Couple a reaction field to the molecular charge loop.
    /// @param solvent Dielectric and cavity parameters, or std::nullopt for vacuum.
    void set_solvation(std::optional<GBSA> solvent);
    /// @return Solvent parameters, empty in vacuum.
    [[nodiscard]] const std::optional<GBSA>& solvation() const;
    /// @return Electrostatic reaction energy at the accepted charges [Frame energy units].
    [[nodiscard]] double last_e_gb() const;
    /// @return Surface free energy [Frame energy units].
    [[nodiscard]] double last_e_surface() const;

    /// @brief Sample the Brillouin zone.
    ///
    /// Folding ±k changes neither energy nor forces, because the folded entry
    /// stands for its own conjugate partner (\(P(-k)=\overline{P(k)}\)). The
    /// full mio mesh also arms the imaginary-residue check of the gradient.
    /// Any mesh change clears the previous results and SCC convergence status.
    /// @param k_points Mesh with at least one point per axis. Default Γ alone,
    ///        which uses the real solver.
    /// @throws std::invalid_argument for an empty axis or non-Γ sampling with a cluster or on-site correction.
    void set_k_points(const ATV::electronic::MonkhorstPack& k_points);
    /// @brief Brillouin-zone sampling.
    /// @return Monkhorst–Pack mesh.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return k_points_; }

    /// @brief Mix orbital Mulliken blocks and include their projected on-site energy and forces.
    /// Reapplying the same integrals in any row order preserves the last results.
    /// At positive electronic temperature, Fermi occupations enter each block and the forces
    /// differentiate the Mermin free energy at fixed temperature and electron count.
    /// Requires mio with atomic SCC. Open-shell clusters need spin constants from set_spin and 0 K.
    /// A lattice requires a neutral singlet cell at Γ and 0 K.
    /// Only lattices supply stress. Excludes LC, Hubbard U, periodic D3, band paths and TD response.
    /// @param rows One row per species, or nullopt to disable. Each spin matrix is symmetric
    ///        with zero ss, one entry for H and four (ss, sp, ps, pp) otherwise [Ha].
    /// @throws std::invalid_argument for invalid tables or incompatible options.
    void set_onsite_correction(std::optional<std::vector<DftbOnsiteIntegral>> rows);
    /// @brief Current on-site table.
    /// @return Shell integrals [Ha], or nullopt when disabled.
    [[nodiscard]] const std::optional<std::vector<DftbOnsiteIntegral>>& onsite_correction() const { return onsite_; }

    /// @brief Select local orbital blocks for self-consistent fully localized limit (FLL) +U.
    /// @param blocks Atomic number to ("s", "p" or "sp", U-J in eV). Empty disables FLL.
    ///        A joint sp block includes the s-p coherences. Hydrogen has only s.
    /// @throws std::invalid_argument Outside restricted mio H/C/N/O clusters, for invalid
    ///         blocks or in combination with LC, on-site integrals or equal-filling U.
    void set_hubbard_correction(std::map<int, std::pair<std::string, double>> blocks);
    /// @return FLL shell blocks and U-J [eV] by atomic number.
    [[nodiscard]] const auto& hubbard_correction() const { return hubbard_correction_; }

    /// @brief Resolve molecular mio SCC fluctuations by valence shell.
    /// @param enabled Mix s and p populations separately using mio-1-1 Hubbard
    ///        energies and neutral occupations. Independent of spin resolution.
    void set_shell_resolved_scc(bool enabled);
    /// @return Whether SCC mixes one fluctuation per shell.
    [[nodiscard]] bool shell_resolved_scc() const { return shell_resolved_scc_; }
    /// @brief Gross Mulliken electron populations, in atom order and then s, p.
    /// @return Populations [e], s only for H. Available with shell SCC or FLL.
    [[nodiscard]] const std::vector<double>& last_shell_populations() const { return last_shell_populations_; }

    /// @brief Set the on-site parameters that go with the spin and Hubbard terms.
    ///
    /// The atomic spin energy uses the diagonal \(W_A\) [eV] of the highest
    /// occupied atomic orbital (H \(W_{ss}\), C/N/O \(W_{pp}\)) and the
    /// Mulliken spin \(m_A=N_{\alpha,A}-N_{\beta,A}\) [e]:
    ///
    /// \[
    ///   E_{\mathrm{spin}}=\tfrac12\sum_A W_A\, m_A^2
    /// \]
    ///
    /// The shell-resolved form is half the quadratic form of the full
    /// symmetric \(W\) in the Mulliken shell spins of each atom.
    ///
    /// The Hubbard term is a Dudarev equal-filling correction after the SCC, on
    /// the Mulliken population \(n_A = n_{\mathrm{val},A}-\Delta q_A\):
    ///
    /// \[
    ///   E_U = \sum_A \tfrac12 U_A\, n_A\bigl(1 - n_A/N_A\bigr),\quad
    ///   N_A = 2\,n_{\mathrm{AO},A}
    /// \]
    ///
    /// On a mesh, sum the Mulliken populations with the k-point weights
    /// before applying the correction. Forces use central differences of
    /// the corrected energy with a new SCC at each displacement. Stress
    /// requires a lattice and includes the strain response of the populations.
    /// At Γ, two SCC solves with opposite atomic potential shifts give this response.
    /// @param w_ha Spin constants per element [Ha]. An open shell and a triplet
    ///        response need them; empty is allowed otherwise. The published PBE
    ///        table is `basis_data::kDftbSpinConstantsPbeHa`.
    /// @param shell_resolved Resolve the spins by shell in a molecular cluster.
    ///        At 0 K a closed shell is unaffected. At positive temperature
    ///        this option requires an open-shell cluster.
    /// @param u_eff \(U_{\mathrm{eff}}\) per atomic number [eV], finite and
    ///        >= 0; zero is off. Needs MioSketch at 0 K.
    /// @throws std::invalid_argument for a value out of range or a combination
    ///         that has no implementation.
    void set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved = false,
                  const std::array<double, 96>& u_eff = {});
    /// @brief Spin constants per element.
    /// @return Constants [Ha]; empty when none are set.
    [[nodiscard]] const std::vector<basis_data::DftbSpinConstant>& spin_w_ha() const { return spin_w_ha_; }
    /// @brief Whether open shells resolve the spin by shell.
    /// @return False for one spin per atom.
    [[nodiscard]] bool shell_resolved_spin() const { return shell_resolved_spin_; }
    /// @brief Effective Hubbard parameters by atomic number.
    /// @return Values [eV]; zero where the correction is off.
    [[nodiscard]] const std::array<double, 96>& u_eff() const { return u_eff_; }

    /// @brief Orbital occupations at Gamma or on a thermal mesh.
    /// @return Unweighted electrons per orbital [0,2] in sampled point order,
    ///         band index fastest. Thermal open shells report all alpha orbitals
    ///         followed by all beta orbitals, each in energy order [0,1] e.
    ///         Empty at 0 K for open shells or meshes beyond Gamma.
    ///         Valid until evaluation or mesh change.
    std::span<const double> last_occupations() const { return occupations_; }
    /// @brief Converged valence electron count for both spins, including k-point weights.
    /// @return Electrons [e] per molecule or cell, even when last_occupations() is empty.
    ///         Zero before the first evaluation or after a failed evaluation.
    double last_electron_count() const;
    /// @brief Last electronic entropy.
    /// @return S/kB [dimensionless].
    double last_entropy() const { return entropy_; }
    /// @brief Last total energy before the entropy subtraction.
    /// @return Internal energy in the units of last_energy(), which is the
    ///         Mermin free energy including repulsion and dispersion.
    double last_internal_energy() const { return in_frame_units_(internal_energy_); }
    /// @brief Release the SCC plan before its private stage storage.
    ~DFTB2() override;
    /// @brief Transfer an unmounted method and its persistent SCC stages.
    /// @param other Method to move; a mounted method cannot be moved.
    DFTB2(DFTB2&& other) noexcept(false);
    DFTB2(const DFTB2&) = delete;
    DFTB2& operator=(const DFTB2&) = delete;
    DFTB2& operator=(DFTB2&&) = delete;

    /// @brief Evaluate energy and charges, preserving existing forces.
    /// @param frame Geometry and overwritten energy/charge outputs.
    /// @return Total (free) energy [Hartree] and iterations of the converged solve.
    ATV::electronic::EnergyResult calc_energy(Frame& frame) override;
    using cpu::Semiempirical::calc_energy;
    /// @brief Evaluate and overwrite energy, charges and forces.
    /// @param frame Geometry and physical output fields.
    void calc_forces(Frame& frame) override;
    /// @brief Evaluate free energy, charges and mechanical cell stress at fixed N and T.
    ///        Atomic +U includes the response of the weighted populations at fixed fractional k points.
    /// @param frame Geometry; kStress receives the extensive virial [eV].
    /// @return Intensive Voigt stress in Frame pressure units [eV/Å³ without
    ///         units].
    /// @throws std::runtime_error for equal-filling +U in a cluster.
    std::array<double, 6> calc_stress(Frame& frame);

    using cpu::Driver<ATV::scc::Phase>::build;
    /// @brief Declare a total-energy source.
    /// @return True.
    bool provides_energy() const override { return true; }
    /// @brief Require the whole electronic system on this rank.
    /// @return True; spatial partitions are unsupported.
    bool requires_full_frame() const override { return true; }
    /// @brief SCC assembly uses local atom indices, not global tag lookup.
    /// @return False.
    bool requires_tag_index() const override { return false; }
    /// @brief Expose this concrete SCC loop to the parent lifecycle ledger.
    /// @return This method's DriverNode.
    cpu::DriverNode* nested_node() const override { return const_cast<DFTB2*>(this); }
    /// @brief Default nested SCC budget.
    /// @return `max_iter()` iterations.
    BigInt default_budget() const override { return max_iter(); }
    /// @brief Evaluate on the parent's Runtime with a bounded SCC budget.
    /// @param ctx Parent execution services.
    /// @param frame Parent geometry and additive output fields.
    /// @param budget Maximum SCC iterations.
    /// @return SCC iterations executed for the physical geometry.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

    /// @brief Extrapolate the SCC starting charges from previous launches.
    ///
    /// Along a trajectory the converged Mulliken \f$\Delta q\f$ is a smooth
    /// function of time, so the previous steps predict the next one. Kolafa's
    /// always-stable predictor–corrector uses the same weights as Gaussian
    /// SCF and GPW, applied to
    /// the \f$[\Delta q, m]\f$ vector, which is the layout `ChargeMixer`
    /// already mixes.
    ///
    /// This changes **where the SCC starts, never where it converges**: the
    /// residual gate is unchanged, so the energy is the same to `tol()` and
    /// only the iteration count moves. History resets automatically when the
    /// species, atom count, Ewald sum, k points or spin parameters change; call
    /// `reset_predictor()` after a geometry discontinuity.
    ///
    /// Off by default — a single point has no history to extrapolate from.
    ///
    /// @param order Kolafa order K (dimensionless, ≥ 0).
    ///              Prediction needs K+2 recorded steps.
    /// @throws std::invalid_argument when `order < 0`.
    void set_predictor(int order = 3);
    /// @brief Kolafa order of the armed predictor.
    /// @return Order; empty without a predictor.
    [[nodiscard]] std::optional<int> predictor_order() const;

    /// @brief Drop the extrapolation history (geometry discontinuity/restart).
    ///        No-op when no predictor is armed.
    void reset_predictor();

    /// @brief Component name token `"dftb2"` (dimensionless).
    std::string name() const override { return "dftb2"; }

    /// @brief Attach the SCC stages to the parent Runtime, when present.
    /// @param ctx Parent build context.
    void build(const BuildContext& ctx) override;

    /// @brief Prepare the spin basis and attach the nested SCC stages.
    /// @param rt Parent runtime with the molecular frame.
    void build_on(Runtime& rt) override;

    /// @brief Release the SCC stages from the parent Runtime.
    /// @param ctx Parent destruction context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief One SCC-DFTB2 evaluation; writes `kEnergy` [eV] to `frame`.
    ///
    /// Parent requests select forces \(F=-\nabla E\) [eV/Å] and stress; this
    /// accumulates extensive `kStress` [eV].
    ///
    /// @param ctx Driver launch context (non-owning `frame` + services).
    /// @throws std::invalid_argument when an open shell has no spin constants
    ///         or when the Frame is empty.
    /// @throws std::runtime_error when the SCC does not converge.
    void launch(const LaunchContext& ctx) override;

    /// @brief `QmEvaluator` name token; same as `name()` (`"dftb2"`).
    std::string qm_evaluator_name() const override { return name(); }
    /// @brief Compile the private QM plan without a persistent Runtime mount.
    /// @param qm_ctx Build context with the molecular species.
    void prepare(const BuildContext& qm_ctx) override;
    /// @brief `QmEvaluator` evaluate; forwards to `launch`.
    /// @param qm_ctx Driver launch context (non-owning `frame` + services).
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }
    // as_embedding() default nullptr

    /// @brief Switch a restricted mio cluster to the complete OB2 1-1 base Hamiltonian.
    /// @param omega Inverse screening length [1/Bohr]. Only 0.3 matches the
    ///        tabulated integrals. Pass nullopt to restore the original SK set.
    /// The SCC tolerance also bounds every density matrix element [e].
    /// calc_forces includes the overlap and screened exchange derivatives.
    /// Mounted evaluations need a full NeighborList spanning the molecule.
    void set_range_separation(std::optional<double> omega);

    /// @return OB2 inverse screening length [1/Bohr], empty for local SCC.
    std::optional<double> range_separation() const { return range_separation_; }

    /// @return Long-range exchange in Frame energy units, zero for local SCC.
    double last_e_exchange() const { return in_frame_units_(e_exchange_); }

    /// @return LC HOMO-LUMO gap in Frame energy units, empty without both levels.
    std::optional<double> last_homo_lumo_gap() const
    {
        if (!gap_)
            return std::nullopt;
        return in_frame_units_(*gap_);
    }

    /// @brief Last D3(BJ) or D4(BJ) dispersion energy (0 without a correction).
    ///
    /// This and the other `last_e_*` terms use the units of last_energy().
    double last_e_disp() const { return in_frame_units_(e_disp_); }

    /// @brief Last band-structure energy \(\sum_k w_k\sum_i n_{ki} \varepsilon_{ki}\).
    ///
    /// The band energy, k-weighted on a mesh and summed over both spin channels
    /// when open shell. It is **not** \(\mathrm{Tr}(\rho H^0)\): the SCC shift
    /// is in \(H\), so this carries \(\sum_A V_A q_A\) on the gross Mulliken
    /// population. Exposed so a difference to a reference can be bisected term
    /// by term rather than only on the total.
    double last_e_band() const { return in_frame_units_(e_band_); }

    /// @brief Last second-order SCC energy \(\tfrac12\sum_{AB}\gamma_{AB}
    ///        \Delta q_A\Delta q_B\).
    double last_e_scc() const { return in_frame_units_(e_scc_); }

    /// @brief Last pair repulsive energy.
    ///
    /// Without +U, the total electronic energy is
    /// `last_internal_energy() - last_e_rep() - last_e_disp()`.
    double last_e_rep() const { return in_frame_units_(e_rep_); }

    /// @brief Last FLL or equal-filling correction in frame energy units.
    double last_e_u() const { return in_frame_units_(e_u_); }

    /// @brief Largest absolute SCC input-output change at exit [e] over atomic
    /// charges, active spins and independent on-site block elements when enabled.
    double last_scc_residual() const { return scc_residual_; }

    /// @brief Last intensive Voigt stress, as returned by stress().
    /// @return Stress in Frame pressure units [eV/Å³ without units]; zero if
    ///         the last evaluation did not request it.
    std::array<double, 6> last_stress() const;

    /// @brief Sample the electrostatic potential of the last converged cluster.
    /// @param positions Nonempty Cartesian triples [Å] away from the nuclei.
    /// @return Electron potential [Hartree/e] in point order, negative for a positive source and zero at infinity.
    /// @throws std::logic_error without a converged cluster calculation.
    /// @throws std::invalid_argument for an empty, nonfinite or singular query.
    [[nodiscard]] std::vector<double> electrostatic_potential(std::span<const std::array<double, 3>> positions) const;

    /// @brief Molecular CM5 charges from the last successful cluster evaluation.
    /// @return Net charges [e] in owned Frame order, negative for electron excess.
    ///         Empty before evaluation, after a failure or control change, and for lattices.
    ///         Copy before the next evaluation or change of settings.
    [[nodiscard]] std::span<const double> last_cm5_charges() const;

    /// @brief Per-atom Mulliken spin population m_A = Nα−Nβ [e] after last launch.
    const std::vector<double>& last_mulliken_spin() const { return last_spin_; }

    /// @brief Vertical linear-response TD-DFTB (Casida) excitation energies at
    ///        the geometry in `frame`.
    ///
    /// Tight-binding time-dependent DFT response (Niehaus, Suhai, Della Sala,
    /// Lugli, Elstner, Seifert, Frauenheim, *Phys. Rev. B* **63**, 085108
    /// (2001), DOI 10.1103/PhysRevB.63.085108). Mulliken transition charges
    /// \(q^{ia}_A=\tfrac12\sum_{\mu\in A}(c_{\mu i}(Sc_a)_\mu
    /// + c_{\mu a}(Sc_i)_\mu)\) [e] contract the coupling kernel
    /// \(K^{S}_{ia,jb}=\sum_{AB}q^{ia}_A\gamma_{AB}q^{jb}_B\) (singlet, the
    /// same \(\gamma_{AB}\) [eV] as the SCC energy) or
    /// \(K^{T}_{ia,jb}=\sum_{A}q^{ia}_A W_A q^{jb}_A\) (triplet, on-site
    /// magnetization kernel). \(W_A\) [eV] is the highest-occupied atomic
    /// orbital (HOAO) diagonal of `spin_w_ha` (H \(W_{ss}\), C/N/O
    /// \(W_{pp}\)) converted Ha→eV with `units::kHartreeInEv`; `spin_w_ha`
    /// itself is [Ha] (atomic units — NOT eV). The Hermitian eigenproblem
    /// \(\Omega F=\omega^2 F\) with
    /// \(\Omega_{ia,jb}=\delta_{ij}\delta_{ab}(\varepsilon_a-\varepsilon_i)^2
    /// +4\lambda\sqrt{\varepsilon_a-\varepsilon_i}\,K_{ia,jb}\,
    /// \sqrt{\varepsilon_b-\varepsilon_j}\) is solved densely.
    ///
    /// **Stateless / Frame-in.** This runs its own converged restricted SCC at
    /// `frame`'s geometry through the same routine `launch()` uses; it does
    /// **not** read a cached ground state, so it is independent of whether (or
    /// where) `launch()` last ran. Cost is one extra SCC solve.
    ///
    /// On an insulating mesh each vertical pair carries a point weight w.
    /// Conjugate the occupied factors in the charges above and use
    /// X = sqrt(w Δε) q. The coupling becomes 4λ X† G X for G = γ or
    /// diag(W). Both members of folded pairs contribute separate columns.
    /// Windows apply per point and the cap applies to the unfolded space.
    ///
    /// **Energies + Γ oscillator strengths** (length form, singlet). No
    /// excited-state gradients. The triplet kernel needs `spin_w_ha` (HOAO
    /// collapse of the published PBE table); empty `spin_w_ha` throws.
    ///
    /// @param frame          Geometry in Frame units (Å if unspecified) and
    ///                       atomic number Z in the atomic_number column.
    ///                       Read-only; nothing is written to it.
    /// @param n_states       Number of lowest excitations to return
    ///                       (dimensionless), 1 ≤ n_states ≤ n_pair.
    /// @param channel        Singlet or triplet spin channel.
    /// @param n_occ_window   Highest-lying occupied orbitals to include
    ///                       (dimensionless); 0 = all occupied.
    /// @param n_virt_window  Lowest-lying virtual orbitals to include
    ///                       (dimensionless); 0 = all virtual.
    /// @param coupling_scale Scale λ on the coupling kernel K (dimensionless).
    ///                       1 = physical response; 0 = the non-interacting
    ///                       limit, where ω reduces to \(\varepsilon_a
    ///                       -\varepsilon_i\) exactly.
    /// @return `TdDftbResult` — excitation energies [eV], the matching
    ///         single-particle gaps [eV], Mulliken transition charges [e], and
    ///         the assembled Casida matrix Ω [eV²].
    /// @throws std::runtime_error when `sk_set != MioSketch`, when a mesh has
    ///         no positive indirect gap or uses a Hubbard correction, when the reference is not closed shell
    ///         (`multiplicity != 1` or an odd electron count), when
    ///         `shell_resolved_spin` is true on the triplet channel, when
    ///         there is no occupied or no virtual orbital, when the pair
    ///         space exceeds the dense cap of 512, when an occupied→virtual
    ///         gap is non-positive, or when a requested Casida eigenvalue ω²
    ///         is zero or negative, including at Γ.
    /// @throws std::invalid_argument when `n_states`, either window, or
    ///         `coupling_scale` is out of range, or when `channel` is
    ///         `triplet` and `spin_w_ha` is empty.
    TdDftbResult td_casida(const Frame& frame, int n_states, TdDftbChannel channel = TdDftbChannel::singlet,
                           int n_occ_window = 0, int n_virt_window = 0, double coupling_scale = 1.0) const;

  protected:
    void validate_components() const override {}
    bool phase_wants_forces(ATV::scc::Phase /*unused*/) const override { return false; }
    bool phase_wants_stress(ATV::scc::Phase /*phase*/) const override { return false; }

  private:
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override
    {
        return run.length_from_angstrom;
    }
    void prepare_neighbor_cell(const Frame& frame) const override;
    /// Solves @p frame, which is in the electronic unit profile. A cluster is made whole meanwhile.
    void compute(Frame& frame, bool forces, bool stress, bool history_step, const LaunchContext* mounted);
    class PredictorStep;
    /// @p neighbors holds the molecular pairs and is null for a lattice.
    void finish_charges(const Frame& frame, const PairList* neighbors);
    void finish_filling(bool multi_k);
    class PredictorStep;
    void finish_charges(const Frame& frame, bool lattice_bc);
    void finish_filling(bool multi_k);
    void publish(Frame& frame, bool forces, bool stress, bool accumulate);
    void accept_units(const Frame& frame);
    void evaluate(Frame& frame, bool forces, bool stress, const LaunchContext* mounted);
    void on_controls_changed_() override { invalidate_results(); }
    void invalidate_results() noexcept override;
    [[nodiscard]] bool requires_stable_rows() const override { return true; }
    [[nodiscard]] bool has_hubbard_u() const;
    friend struct internal::Dftb2PredictorProbe;
    friend class cpu::internal::FrameEvaluation<DFTB2>;
    struct Workspace;
    std::variant<DftbSkSet, SlaterKosterSet> sk_set_;
    [[nodiscard]] const SlaterKosterSet* imported_set() const { return std::get_if<SlaterKosterSet>(&sk_set_); }
    DftbBoundary boundary_;
    int charge_;
    int multiplicity_;
    double electronic_temperature_;
    std::array<double, 3> electric_field_{};
    std::vector<std::array<StorageReal, 3>> point_charge_positions_;
    std::vector<StorageReal> point_charges_;
    std::vector<std::array<double, 3>> point_charge_forces_;
    std::optional<std::vector<StorageReal>> external_potential_;
    std::optional<std::vector<std::array<StorageReal, 3>>> external_potential_gradient_;
    double ewald_cutoff_ = 10.0;
    double ewald_accuracy_ = 1e-8;
    std::optional<Dispersion> dispersion_;
    const DftbD3* d3() const { return dispersion_ ? std::get_if<DftbD3>(&*dispersion_) : nullptr; }
    const DftbD4* d4() const { return dispersion_ ? std::get_if<DftbD4>(&*dispersion_) : nullptr; }
    ATV::electronic::MonkhorstPack k_points_;
    std::vector<basis_data::DftbSpinConstant> spin_w_ha_;
    bool shell_resolved_spin_ = false;
    bool shell_resolved_scc_ = false;
    std::vector<double> last_shell_populations_;
    std::array<double, 96> u_eff_{};
    std::map<int, std::pair<std::string, double>> hubbard_correction_;
    std::optional<std::vector<DftbOnsiteIntegral>> onsite_;
    std::optional<double> range_separation_;
    double e_exchange_ = 0;
    std::optional<double> gap_;
    std::unique_ptr<Workspace> workspace_;
    std::vector<double> occupations_;
    double entropy_ = 0, internal_energy_ = 0;
    double e_band_ = 0;
    double e_scc_ = 0;
    double e_rep_ = 0;
    double e_disp_ = 0;
    double e_u_ = 0;
    double scc_residual_ = 0;
    std::array<double, 6> last_stress_{}; // eV/Å³
    double stress_scale_ = 1;
    std::vector<double> last_dq_; // population minus reference
    std::vector<double> last_spin_;
};

} // namespace ATV::cpu::semiempirical
