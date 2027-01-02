/// @file cpu/semiempirical/dftb3_method.h
/// @brief Declaration of the SCC-DFTB3 method. Include dftb3.h to use it.
#pragma once

#include <array>
#include <concepts>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/internal/frame_evaluation.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief Terms retained in the cubic charge energy of 3ob.
enum class DftbThirdOrder
{
    full,    ///< Include both directed derivatives of every pair.
    diagonal ///< Retain only the derivative of each on-site Hubbard parameter.
};

/// @brief SCC-DFTB3 energy (+ optional analytic nuclear forces) for H/C/N/O and 3ob P/S.
///
/// Third-order self-consistent-charge DFTB (Gaus et al., J. Chem. Theory
/// Comput. **7**, 931 (2011), DOI 10.1021/ct100684s) on top of the
/// Elstner DFTB2 skeleton: electronic tight-binding + second-order SCC +
/// third-order charge fluctuation (\(U^{\mathrm{d}}\), \(\Gamma_{AB}\)) +
/// pair repulsive. Integrals, onsite energies and Hubbard \(U\) come from
/// static 3ob-3-1 or mio-style tables. Third-order Hubbard derivatives
/// \(U^{\mathrm d}=dU/dq\) are separate. Supply them explicitly for neutral
/// closed shells unless you specify an electronic temperature or the 3ob
/// frame contains phosphorus or sulfur. Both use the full spd basis from
/// Gaus et al., J. Chem. Theory Comput. 10, 1518 (2014), DOI 10.1021/ct401002w.
/// An unsupported element or missing pair throws.
///
/// The SCC potential is the exact derivative
/// \f$V_A=\partial(E^{(2)}+E^{(3)})/\partial\Delta q_A\f$, so the band
/// energy double-counts by \f$E^{(2)}+2E^{(3)}\f$ (Euler:
/// \f$\sum_A\Delta q_A V_A = 2E^{(2)}+3E^{(3)}\f$). Both live in
/// `internal/dftb3_scc.h`.
///
/// Nuclear forces are the **closed-form** gradient at the converged SCC
/// density — Hellmann–Feynman \f$\partial H^0/\partial R\f$, Pulay
/// \f$-W\,\partial S/\partial R\f$ with the energy-weighted density
/// \f$W_{\mu\nu}=\sum_o n_o\varepsilon_o C_{\mu o}C_{\nu o}\f$, the SCC shift
/// on \f$\partial S/\partial R\f$, the fixed-Δq
/// \f$\partial(E^{(2)}+E^{(3)})/\partial R\f$ (both the \f$\gamma\f$ and the
/// non-symmetric \f$\Gamma\f$ radial derivatives), and the pair repulsive
/// gradient. Because \f$H=\partial E/\partial P\f$ exactly, the density is stationary and no
/// coupled-perturbed charge response is needed.
///
/// **ThreeOb:** The default cluster ignores the Frame cell. Select
/// DftbBoundary::lattice for full 3D sampling (Γ by default), Ewald electrostatics,
/// image-summed orbitals and repulsion, and configurable DampXH. Both boundaries
/// publish gross Mulliken charges. A lattice requires neutrality and no spin polarization.
/// Odd electron counts in a cell require positive temperature.
/// A cluster accepts a net charge and uses collinear spin for multiplicity
/// above one. Supply spin constants with set_spin(). A mounted open shell needs
/// a full NeighborList spanning all atoms for the Coulomb tail.
/// Mounted P/S or positive-temperature lattices need full image rows even at Gamma.
///
/// **MioSketch PBC:** Γ-point lattice-image walk for H⁰/S, γ/Γ, repulsive, and analytic
/// forces (same shape as DFTB2 MioSketch). Closed shell only; no multi-k,
/// no cell stress, no dispersion.
///
/// Frame positions, energies, charges and forces follow the run unit style,
/// and so do last_energy(), last_e2() and last_e3().
///
/// @code
///   cpu::semiempirical::DFTB3 dftb3{cpu::semiempirical::DftbSkSet::ThreeOb};
///   dftb3.set_hubbard_derivatives(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
///   dftb3.set_hydrogen_damping(3.5);
///   dftb3.calc_forces(frame);
///   eval.on(evaluate::Phase::evaluate).add(std::move(dftb3));
/// @endcode
class DFTB3 : public cpu::Semiempirical,
              public cpu::QmEvaluator,
              public cpu::NeighborConsumer,
              public ATV::semiempirical::SccControls
{
  public:
#include "dftb3/charge.inc"
#include "dftb3/periodic.inc"
#include "dftb3/spin.inc"
#include "dftb3/third_order.inc"

    /// @return Electronic temperature [K], zero by default.
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }
    /// @brief Ordered eigenvalues of the last accepted restricted 3ob molecule.
    /// @return Frame energies (eV for electronic), including virtual levels, valid until
    ///         the next evaluation. Empty without such a result.
    [[nodiscard]] std::span<const double> last_orbital_energies() const { return orbital_energies_; }
    /// @brief HOMO-LUMO separation at the zero-temperature electron count.
    /// @return For N electrons, level N/2 + 1 minus level N/2 (one-based) in Frame energy
    ///         units, even for thermal filling. Empty without a spectrum or a virtual level.
    [[nodiscard]] std::optional<double> last_homo_lumo_gap() const { return homo_lumo_gap_; }
    /// @return Occupations [e] in ascending energy order within each spin channel or k point.
    ///         Restricted molecules sum both spins in the order of last_orbital_energies().
    ///         Open shells list all alpha levels followed by all beta levels.
    ///         Lattice occupations sum both spins and exclude k-point weights. Empty for MioSketch.
    [[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }
    /// @brief Count both spins in the accepted density, using normalized k-point weights.
    /// @return Valence electrons [e] per molecule or cell, zero without an accepted result.
    [[nodiscard]] double last_electron_count() const { return electron_count_; }
    /// @return Electronic entropy in units of the Boltzmann constant.
    [[nodiscard]] double last_entropy() const { return entropy_; }
    /// @return Internal energy before subtracting TS, in the units of last_energy().
    [[nodiscard]] double last_internal_energy() const
    {
        return electronic_temperature_ > 0 ? in_frame_units_(internal_energy_) : last_energy();
    }

    /// @brief Slater–Koster parameter set.
    /// @return Set given at construction.
    [[nodiscard]] DftbSkSet sk_set() const;
    /// @brief Spatial boundary.
    /// @return Cluster or three-dimensional lattice.
    [[nodiscard]] DftbBoundary boundary() const;

    /// @brief Add geometry-only D3(BJ) energy, forces and lattice stress after 3ob charge convergence.
    /// @param d3 Damping and cutoff [Å] with the same boundary as the Hamiltonian,
    ///           or std::nullopt to remove dispersion. Configure before building the driver.
    void set_dispersion(std::optional<DftbD3> d3);
    /// @brief Read the 3ob dispersion correction.
    /// @return Selected dispersion or std::nullopt (default).
    [[nodiscard]] const std::optional<DftbD3>& dispersion() const { return dispersion_; }
    /// @return Full list consumer for open shells, D3, periodic thermal filling, a mesh, diagonal SCC or a bound P/S lattice.
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override;
    /// @return Maximum reach of periodic SCC and dispersion [Å].
    ///         Open shells also require coverage of the entire molecule.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    /// @brief Reserve converted D3 positions after a halo grows.
    /// @param frame Driver frame with the current image capacity.
    void prepare_neighbor_cell(const Frame& frame) const override;
    /// @return Both directions of each molecular or periodic pair.
    [[nodiscard]] inline NeighborListMode neighbor_list_mode() const override;
    /// @return Image positions and identities read by the periodic mesh.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Convert the cutoff to the list owner's length units.
    /// @param run Unit system of the attached driver.
    /// @return Scale from Å to run length.
    [[nodiscard]] inline units::Conversion cutoff_conversion(const units::UnitSystem& run) const override;

    /// @brief Set short-range screening for 3ob pairs containing hydrogen, including H–H.
    /// @param exponent Finite positive dimensionless exponent (default 4 for 3ob).
    ///        std::nullopt disables damping without changing the cubic approximation.
    /// @throws std::invalid_argument for an invalid exponent or enabling damping on MioSketch.
    void set_hydrogen_damping(std::optional<double> exponent);
    /// @brief Hydrogen damping for both charge orders.
    /// @return Dimensionless exponent or std::nullopt for undamped screening.
    [[nodiscard]] std::optional<double> hydrogen_damping() const;

    /// @brief Set the Hubbard derivatives \(U^{\mathrm d}=dU/dq\). Every
    ///        element of an evaluated Frame needs one. Ions, open shells and systems with
    ///        an explicit temperature start with the published 3ob table.
    ///        ThreeOb frames containing P or S use it when no table is set.
    /// @param derivatives_ha Value per atomic number [Ha], finite. Zero marks
    ///        an element without a value, except that an explicit all-zero table
    ///        selects the second-order limit for a ThreeOb cluster. The published 3ob-3-1 table is
    ///        `basis_data::k3obHubbardDerivsHa`.
    /// @throws std::invalid_argument for a non-finite value.
    void set_hubbard_derivatives(const std::array<double, 96>& derivatives_ha);
    /// @brief Hubbard derivatives by atomic number.
    /// @return The supplied table [Ha], including explicit zeros, or std::nullopt before it is set.
    [[nodiscard]] const std::optional<std::array<double, 96>>& hubbard_du_ha() const;

    /// @brief Vertical excitations of a neutral closed-shell ThreeOb cluster at 0 K.
    /// @param frame Atomic numbers and positions in Frame units. Frame and last results are preserved.
    /// @param n_states Number of lowest roots, at least one.
    /// @param n_occ_window Highest occupied orbitals to retain (zero selects all).
    /// @param n_virt_window Lowest virtual orbitals to retain (zero selects all).
    /// @param channel Singlets use the SCC charge Hessian. Triplets require set_spin() with atomic
    ///        constants [Ha] and have zero electric dipole strength.
    /// @return Energies [eV], transition dipoles [e·Å], oscillator strengths and dense response (up to 512 pairs).
    /// @throws std::invalid_argument if the Hubbard derivative table is missing or incomplete.
    /// @throws std::runtime_error if an orbital gap or a requested Casida eigenvalue ω² is zero or negative.
    [[nodiscard]] TdDftbResult td_casida(const Frame& frame, int n_states, int n_occ_window = 0, int n_virt_window = 0,
                                         TdDftbChannel channel = TdDftbChannel::singlet) const;

    /// @brief Component name token `"dftb3"` (dimensionless).
    [[nodiscard]] inline std::string name() const override;

    /// @brief Replace the energy and gross charges, preserving forces.
    /// @param frame Atomic numbers and positions in Frame units.
    /// @return Mermin free energy [Hartree] and iterations of the converged solve.
    ATV::electronic::EnergyResult calc_energy(Frame& frame) override;
    using cpu::Semiempirical::calc_energy;
    /// @brief Replace energy, gross charges and nuclear forces.
    /// @param frame Atomic numbers and positions in Frame units.
    void calc_forces(Frame& frame) override;

    /// @brief Prepare 3ob matrices, force scratch and the nested SCC plan.
    /// @param ctx Driver frame and parent runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Release the 3ob plan and its storage.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief One SCC-DFTB3 evaluation; adds `kEnergy` in Frame units.
    ///
    /// A force request also adds \(F=-\nabla (E-TS)\) in Frame units.
    ///
    /// @param ctx Driver launch context (non-owning `frame` + services).
    /// @throws std::invalid_argument when an element has no Hubbard
    ///         derivative or when the Frame is empty.
    /// @throws std::runtime_error on SCC nonconvergence.
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] inline std::string qm_evaluator_name() const override;
    /// @brief Prepare the 3ob storage with an SCC plan of its own: nothing stays
    ///        attached to the Runtime of the coupling.
    /// @param qm_ctx Build context with the private QM frame.
    inline void prepare(const BuildContext& qm_ctx) override;
    inline void evaluate(const LaunchContext& qm_ctx) override;

    /// @brief Last second-order SCC double-counting term \(E^{(2)}\) in the
    ///        units of last_energy().
    [[nodiscard]] double last_e2() const;

    /// @brief Last third-order term \(E^{(3)}\) in the units of last_energy().
    [[nodiscard]] double last_e3() const;

    /// @brief Maximum charge or spin residual at exit [e]; below `tol()`
    ///        whenever `launch` returned (it throws otherwise).
    [[nodiscard]] double last_scc_residual() const;

  private:
    [[nodiscard]] bool needs_scc_images_() const;
    std::optional<DftbD3> dispersion_;
    Sampling sampling_;
    bool mesh_ = false;
    DftbThirdOrder third_order_ = DftbThirdOrder::full;
    struct Molecular;
    std::shared_ptr<Molecular> workspace_;
    [[nodiscard]] const std::array<double, 96>& require_derivatives_(const Frame& frame) const;
    void prepare_(Frame& frame, Runtime* host);
    void evaluate_(Frame& frame, bool want_forces, const LaunchContext* launch_ctx,
                   std::array<double, 6>* stress = nullptr);
    double molecular(Frame& frame, const std::array<double, 96>& derivatives, bool want_forces,
                     const LaunchContext* launch_ctx, std::array<double, 6>* stress = nullptr);
    void set_temperature_(double kelvin);
    double electronic_temperature_ = 0;
    double internal_energy_ = std::numeric_limits<double>::quiet_NaN();
    double entropy_ = 0;
    double electron_count_ = 0;
    std::vector<double> orbital_energies_;
    std::optional<double> homo_lumo_gap_;
    std::vector<double> occupations_;
    double e2_ = 0;
    double e3_ = 0;
    double scc_residual_ = 0;
    bool warned_mixed_set_ = false;
    DftbSkSet sk_set_;
    DftbBoundary boundary_;
    int charge_;
    int multiplicity_;
    bool shell_resolved_spin_ = false;
    std::vector<basis_data::DftbSpinConstant> spin_w_ha_;
    std::vector<double> last_spin_;
    friend class cpu::internal::FrameEvaluation<DFTB3>;
    void invalidate_results() noexcept override { clear_results_(); }
    void clear_results_() noexcept override;
    std::optional<double> hydrogen_damping_;
    std::optional<std::array<double, 96>> hubbard_du_ha_;
};

} // namespace ATV::cpu::semiempirical
