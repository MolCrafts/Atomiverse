/// @file cpu/semiempirical/dftb3.h
/// @brief SCC-DFTB3 multi-element method (static in-tree SK tables, CPU).
#pragma once

#include <array>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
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
/// publish gross Mulliken charges. The lattice requires a neutral closed shell.
/// A cluster accepts a net charge and uses collinear spin at 0 K for multiplicity
/// above one. Supply spin constants with set_spin(). A mounted open shell needs
/// a full NeighborList spanning all atoms for the Coulomb tail.
/// Mounted P/S lattices need full image rows even at Gamma.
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
    /// @brief DFTB3.
    /// @param sk_set Slater–Koster parameter set: ThreeOb as an isolated
    ///        cluster, or MioSketch in its image sum. MioSketch with the 3ob
    ///        \(U^{\mathrm d}\) mixes two sets and matches no published
    ///        parameterization.
    /// @param charge Net molecular charge [e]. Positive removes electrons.
    /// @param multiplicity Spin multiplicity 2S+1, dimensionless.
    explicit DFTB3(DftbSkSet sk_set, int charge = 0, int multiplicity = 1)
        : DFTB3(sk_set, sk_set == DftbSkSet::MioSketch ? DftbBoundary::lattice : DftbBoundary::cluster, charge,
                multiplicity)
    {
    }

    /// @brief Select a 3ob cluster or three-dimensional lattice with Ewald SCC.
    /// @param sk_set Slater–Koster set.
    /// @param boundary Spatial boundary. MioSketch only accepts lattice.
    /// @param charge Net charge [e]. A ThreeOb cluster must retain a positive
    ///        electron count within the basis capacity. A lattice requires zero.
    /// @param multiplicity Spin multiplicity 2S+1, consistent with the electron count.
    ///        A lattice requires a singlet.
    DFTB3(DftbSkSet sk_set, DftbBoundary boundary, int charge = 0, int multiplicity = 1)
        : SccControls("DFTB3", 50, sk_set == DftbSkSet::ThreeOb ? 0.65 : 0.3), sk_set_(sk_set), boundary_(boundary),
          charge_(charge), multiplicity_(multiplicity)
    {
        if (multiplicity < 1 || (multiplicity > 1 && boundary != DftbBoundary::cluster))
            throw std::invalid_argument("DFTB3: multiplicity must be positive and open shells require a 3ob cluster");
        if (sk_set == DftbSkSet::ThreeOb)
            hydrogen_damping_ = 4.0;
        if ((boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice) ||
            (sk_set == DftbSkSet::MioSketch && boundary != DftbBoundary::lattice))
            throw std::invalid_argument("DFTB3: unsupported boundary for SK set");
        if (charge != 0 && (sk_set != DftbSkSet::ThreeOb || boundary != DftbBoundary::cluster))
            throw std::invalid_argument("DFTB3: nonzero charge requires a ThreeOb cluster");
        if (charge != 0 || multiplicity > 1)
            hubbard_du_ha_ = basis_data::k3obHubbardDerivsHa;
    }

    /// @return Net molecular charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Use the published derivatives for a neutral restricted 3ob molecule.
    /// @param sk_set ThreeOb parameter set.
    /// @param electronic_temperature Fermi temperature [K], finite and nonnegative.
    DFTB3(DftbSkSet sk_set, double electronic_temperature)
        : DFTB3(sk_set, DftbBoundary::cluster, electronic_temperature)
    {
    }

    /// @brief Use Fermi occupations in every molecular SCC step.
    /// @param sk_set ThreeOb parameter set.
    /// @param boundary Must be cluster.
    /// @param electronic_temperature Temperature [K]. At zero, degenerate frontier levels share electrons equally.
    DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature);

    /// @return Electronic temperature [K], zero by default.
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }
    /// @return Closed-shell molecular occupations in energy order [e], empty otherwise.
    [[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }
    /// @return Electrons in the last molecular density [e], zero without molecular occupations.
    [[nodiscard]] double last_electron_count() const
    {
        return std::accumulate(occupations_.begin(), occupations_.end(), 0.);
    }
    /// @return Electronic entropy in units of the Boltzmann constant.
    [[nodiscard]] double last_entropy() const { return entropy_; }
    /// @return Internal energy before subtracting TS, in the units of last_energy().
    [[nodiscard]] double last_internal_energy() const
    {
        return electronic_temperature_ > 0 ? in_frame_units_(internal_energy_) : last_energy();
    }

    /// @brief Slater–Koster parameter set.
    /// @return Set given at construction.
    [[nodiscard]] DftbSkSet sk_set() const { return sk_set_; }
    /// @brief Spatial boundary.
    /// @return Cluster or three-dimensional lattice.
    [[nodiscard]] DftbBoundary boundary() const { return boundary_; }

    /// @return Fixed spin multiplicity 2S+1.
    [[nodiscard]] int multiplicity() const { return multiplicity_; }
    /// @brief Set the on-site collinear spin interaction for a 3ob molecule.
    /// @param w_ha Spin constants by element [Ha].
    /// @param shell_resolved Use full shell matrices instead of the outer-shell diagonal.
    void set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved = false);
    /// @return Supplied spin constants [Ha].
    [[nodiscard]] const auto& spin_w_ha() const { return spin_w_ha_; }
    /// @return Whether s and p spin populations are mixed separately.
    [[nodiscard]] bool shell_resolved_spin() const { return shell_resolved_spin_; }
    /// @return Atomic Mulliken alpha minus beta populations [e] in frame order.
    [[nodiscard]] const std::vector<double>& last_mulliken_spin() const { return last_spin_; }

    using Sampling = std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList>;
    /// @brief Set the Brillouin-zone quadrature for a periodic 3ob cell at zero temperature.
    /// @param sampling Regular mesh or explicit fractional coordinates with nonnegative relative weights.
    void set_k_points(Sampling sampling);
    /// @return Configured sampling, defaulting to Γ alone.
    [[nodiscard]] const Sampling& k_points() const { return sampling_; }
    /// @brief Select the cubic charge expansion independently of hydrogen damping.
    /// @param order Full (default) or diagonal. For electron excess q, diagonal
    ///        gives E3 = sum(U' q^3)/6 and a local potential U' q^2/2.
    /// @throws std::invalid_argument for diagonal order with MioSketch.
    void set_third_order(DftbThirdOrder order);
    /// @return Selected cubic approximation.
    [[nodiscard]] DftbThirdOrder third_order() const { return third_order_; }

    /// @brief Add geometry-only D3(BJ) energy, forces and lattice stress after 3ob charge convergence.
    /// @param d3 Damping and cutoff [Å] with the same boundary as the Hamiltonian,
    ///           or std::nullopt to remove dispersion. Configure before building the driver.
    void set_dispersion(std::optional<DftbD3> d3);
    /// @brief Read the 3ob dispersion correction.
    /// @return Selected dispersion or std::nullopt (default).
    [[nodiscard]] const std::optional<DftbD3>& dispersion() const { return dispersion_; }
    /// @return Full list consumer for open shells, D3, a mesh or diagonal periodic SCC.
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override
    {
        return needs_scc_images_() || dispersion_ || multiplicity_ > 1 ? this : nullptr;
    }
    /// @return Maximum reach of periodic SCC and dispersion [Å].
    ///         Open shells also require coverage of the entire molecule.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    /// @brief Reserve converted D3 positions after a halo grows.
    /// @param frame Driver frame with the current image capacity.
    void prepare_neighbor_cell(const Frame& frame) const override;
    /// @return Both directions of each molecular or periodic pair.
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @return Image positions and identities read by the periodic mesh.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Convert the cutoff to the list owner's length units.
    /// @param run Unit system of the attached driver.
    /// @return Scale from Å to run length.
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override
    {
        return run.length_from_angstrom;
    }

    /// @brief Set short-range screening for 3ob pairs containing hydrogen, including H–H.
    /// @param exponent Finite positive dimensionless exponent (default 4 for 3ob).
    ///        std::nullopt disables damping without changing the cubic approximation.
    /// @throws std::invalid_argument for an invalid exponent or enabling damping on MioSketch.
    void set_hydrogen_damping(std::optional<double> exponent);
    /// @brief Hydrogen damping for both charge orders.
    /// @return Dimensionless exponent or std::nullopt for undamped screening.
    [[nodiscard]] std::optional<double> hydrogen_damping() const { return hydrogen_damping_; }

    /// @brief Set the Hubbard derivatives \(U^{\mathrm d}=dU/dq\). Every
    ///        element of an evaluated Frame needs one. Ions, open shells and molecules with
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
    [[nodiscard]] const std::optional<std::array<double, 96>>& hubbard_du_ha() const { return hubbard_du_ha_; }

    /// @brief Vertical singlets of a neutral closed-shell ThreeOb cluster at 0 K, with the full SCC charge Hessian.
    /// @param frame Atomic numbers and positions in Frame units. Frame and last results are preserved.
    /// @param n_states Number of lowest roots, at least one.
    /// @param n_occ_window Highest occupied orbitals to retain (zero selects all).
    /// @param n_virt_window Lowest virtual orbitals to retain (zero selects all).
    /// @return Energies [eV], transition dipoles [e·Å], oscillator strengths and dense response (up to 512 pairs).
    /// @throws std::invalid_argument if the Hubbard derivative table is missing or incomplete.
    /// @throws std::runtime_error if an orbital gap or a requested Casida eigenvalue ω² is zero or negative.
    [[nodiscard]] TdDftbResult td_casida(const Frame& frame, int n_states, int n_occ_window = 0,
                                         int n_virt_window = 0) const;

    /// @brief Component name token `"dftb3"` (dimensionless).
    [[nodiscard]] std::string name() const override { return "dftb3"; }

    /// @brief Replace the energy and gross charges, preserving forces.
    /// @param frame Atomic numbers and positions in Frame units.
    /// @return Mermin free energy [Hartree] and iterations of the converged solve.
    ATV::electronic::EnergyResult calc_energy(Frame& frame) override;
    using cpu::Semiempirical::calc_energy;
    /// @brief Replace energy, gross charges and nuclear forces.
    /// @param frame Atomic numbers and positions in Frame units.
    void calc_forces(Frame& frame) override;

    /// @brief Analytic mechanical stress of a periodic ThreeOb cell at fixed fractional k points.
    /// @param frame Atomic numbers, positions and periodic cell in Frame units.
    /// Replaces energy, gross charges and the extensive virial (stress times volume)
    /// in Frame units. Leaves nuclear forces unchanged.
    /// @return Minus the energy derivative with respect to strain per volume in
    /// Frame pressure units (eV/Å³ for electronic), ordered xx, yy, zz, xy, xz, yz.
    /// @throws std::invalid_argument for a cluster or MioSketch.
    std::array<double, 6> calc_stress(Frame& frame);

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

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    /// @brief Prepare the 3ob storage with an SCC plan of its own: nothing stays
    ///        attached to the Runtime of the coupling.
    /// @param qm_ctx Build context with the private QM frame.
    void prepare(const BuildContext& qm_ctx) override { prepare_(qm_ctx.frame, nullptr); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

    /// @brief Last second-order SCC double-counting term \(E^{(2)}\) in the
    ///        units of last_energy().
    [[nodiscard]] double last_e2() const { return in_frame_units_(e2_); }

    /// @brief Last third-order term \(E^{(3)}\) in the units of last_energy().
    [[nodiscard]] double last_e3() const { return in_frame_units_(e3_); }

    /// @brief Maximum charge or spin residual at exit [e]; below `tol()`
    ///        whenever `launch` returned (it throws otherwise).
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }

  private:
    [[nodiscard]] bool needs_scc_images_() const
    {
        return mesh_ || (boundary_ == DftbBoundary::lattice && third_order_ == DftbThirdOrder::diagonal);
    }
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
    double electronic_temperature_ = 0;
    double internal_energy_ = 0;
    double entropy_ = 0;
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
    void clear_results_() override;
    std::optional<double> hydrogen_damping_;
    std::optional<std::array<double, 96>> hubbard_du_ha_;
};

} // namespace ATV::cpu::semiempirical
