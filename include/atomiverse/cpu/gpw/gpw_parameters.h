/// @file cpu/gpw/gpw_parameters.h
/// @brief Parameters of a GPW DFT method, shared by both backends.
#pragma once

#include <array>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/core/gpw/dispersion.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/k_points.h"
#include "atomiverse/electronic/smearing.h"
#include "atomiverse/molpy.hpp"

namespace ATV::cpu::gpw
{

/// @brief Gross symmetrized PS or atom-local elementwise PS.
enum class PlusUProjector
{
    GrossMulliken,
    NetMulliken
};

/// @brief Dudarev DFT+U on one element / angular-momentum shell.
struct PlusU
{
    molrs::Element element = molrs::Element::H; ///< Correlated element (e.g. Ni).
    int l = 2;                                  ///< Angular momentum of the correlated shell (d → 2).
    double u_minus_j_ev = 0.0;                  ///< Effective U−J [eV]; converted to Ha inside.

    PlusUProjector projector = PlusUProjector::GrossMulliken; ///< One convention per solve.

    PlusU() = default;
    /// @brief Select a correlated shell.
    /// @param species Correlated species.
    /// @param shell Angular momentum.
    /// @param interaction_ev Effective interaction U-J [eV].
    /// @param occupation Net requires Γ UKS without OT or smearing.
    PlusU(molrs::Element species, int shell, double interaction_ev,
          PlusUProjector occupation = PlusUProjector::GrossMulliken)
        : element(species), l(shell), u_minus_j_ev(interaction_ev), projector(occupation)
    {
    }
};

/// @brief Per-element GPW inputs: contracted Gaussian basis + GTH potential.
///
/// The method maps every atom's Z (`kAtom_atomic_number`) onto the matching
/// kind; a Z with no kind throws at `build()` / `calc_energy()`.
struct Kind
{
    molrs::Element element; ///< Element this entry applies to.
    GaussianBasis basis;    ///< Contracted Gaussian basis (e.g. DZVP-MOLOPT-SR-GTH).
    GthPotential pot;       ///< GTH pseudopotential (e.g. GTH-PADE-q1).

    /// @brief Bind one element to its basis and pseudopotential.
    /// @param species Element (Z) the entry applies to.
    /// @param orbitals Contracted Gaussian basis for that element.
    /// @param core GTH pseudopotential for that element.
    Kind(molrs::Element species, GaussianBasis orbitals, GthPotential core);
};

/// @brief Reject an `XCType` GPW does not evaluate.
///
/// Supported: PADE, PBE, PBEsol, RevPBE, RPBE, BLYP, OptB88VdW. LSDA,
/// hybrids, range-separated hybrids, double hybrids and Custom throw.
/// A wider catalog than this method implements is allowed; this does not
/// add the missing kernels.
inline void require_gpw_xc(xc::XCType xc)
{
    switch (xc)
    {
    case xc::XCType::PADE:
    case xc::XCType::PBE:
    case xc::XCType::PBEsol:
    case xc::XCType::RevPBE:
    case xc::XCType::RPBE:
    case xc::XCType::BLYP:
    case xc::XCType::OptB88VdW:
        return;
    default:
        throw std::invalid_argument("GpwDft: XCType is not a GPW functional (PADE, PBE, PBEsol, "
                                    "RevPBE, RPBE, BLYP, OptB88VdW)");
    }
}

/// @brief The k points of a GPW calculation: a regular mesh or an explicit list.
using KSampling = std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList>;

/// @brief What `cpu::gpw::GpwDft` and `cuda::gpw::GpwDft` solve, and how: the
///        base class that gives both the same constructor checks, setters and
///        getters.
///
/// Kinds, cutoffs and functional are fixed at construction. Every `set_*`
/// checks its values at once; a rule that joins two of them is checked by
/// `build()` and by every solve. A new value takes effect at the next solve.
/// Setters that change the physical problem or its discretization also
/// disqualify the last result as a reference for correlation and warm starts.
class GpwParameters
{
  public:
    GpwParameters& operator=(const GpwParameters&) = delete;
    GpwParameters& operator=(GpwParameters&&) = delete;

    // ── Fixed at construction ─────────────────────────────────────────
    /// @brief Per-element basis + GTH potential, matched on Z (`kAtom_atomic_number`).
    [[nodiscard]] const std::vector<Kind>& kinds() const { return kinds_; }
    /// @brief Density grid cutoff [Ry].
    [[nodiscard]] double cutoff_ry() const { return cutoff_ry_; }
    /// @brief LDA (PADE) or GGA exchange–correlation.
    [[nodiscard]] xc::XCType xc() const { return xc_; }
    /// @brief Explicit cutoffs below the finest grid [Ry], in descending order.
    [[nodiscard]] const std::vector<double>& subgrid_cutoffs_ry() const { return subgrid_cutoffs_ry_; }

    // ── Self-consistency ──────────────────────────────────────────────
    /// @brief SCF convergence thresholds.
    /// @param tol Energy change between two iterations [Hartree], > 0. Default 1e-8.
    /// @param residual Largest entry of the orthonormal commutator of
    ///        Hamiltonian and density [Hartree], > 0. Unset, it is 10³·tol but
    ///        at most 1e-5: forces need it to shrink with the energy change.
    /// @throws std::invalid_argument when a threshold is not finite and > 0.
    void set_convergence(double tol, std::optional<double> residual = {});
    /// @brief SCF energy convergence [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Commutator residual threshold of the SCF [Hartree].
    [[nodiscard]] double residual_tol() const;

    /// @brief Cap on the SCF iterations.
    /// @param max_iter Iterations, >= 0. Default 100. Zero evaluates the
    ///        Hamiltonian at a supplied density without iterating.
    /// @throws std::invalid_argument when @p max_iter < 0.
    void set_max_iter(int max_iter);
    /// @brief Maximum SCF iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Pulay extrapolation of the Kohn–Sham matrix.
    /// @param history Matrices kept, >= 0. Default 6. Zero selects linear
    ///        density mixing.
    /// @throws std::invalid_argument when @p history < 0.
    void set_diis(int history);
    /// @brief DIIS history length; 0 for linear density mixing.
    [[nodiscard]] int diis_history() const { return diis_history_; }

    /// @brief Linear density mixing. It is the whole update without DIIS, and
    ///        damps the DIIS steps of smeared and DFT+U calculations.
    /// @param fraction Part of the new density (dimensionless), in (0, 1]. Default 0.5.
    /// @throws std::invalid_argument when @p fraction is outside (0, 1].
    void set_mixing(double fraction);
    /// @brief Linear density mixing fraction (dimensionless).
    [[nodiscard]] double mix_beta() const { return mix_beta_; }

    /// @brief Raise the virtual levels in the Γ-point diagonalization.
    /// @param shift_ha Shift [Hartree], >= 0. Default 0.
    /// @throws std::invalid_argument when @p shift_ha is not finite and >= 0.
    void set_level_shift(double shift_ha);
    /// @brief Virtual level shift [Hartree].
    [[nodiscard]] double level_shift() const { return level_shift_; }

    /// @brief Minimize the energy over the occupied orbitals instead of
    ///        diagonalizing the Hamiltonian.
    ///
    /// The occupied orbitals stay filled, so `build()` refuses it together with
    /// `set_smearing`; diagonalize there.
    /// @param on Use the orbital transformation (OT). Default off.
    void set_orbital_transformation(bool on);
    /// @brief Whether the OT minimizer replaces diagonalization.
    [[nodiscard]] bool use_ot() const { return use_ot_; }

    // ── Occupations ───────────────────────────────────────────────────
    /// @brief Collinear spin-polarized Kohn–Sham (UKS). Without this call the
    ///        method fills one spatial orbital per pair of electrons. The spin
    ///        counts must sum to the valence count minus the cell charge.
    /// @param n_alpha Valence electrons with spin up, >= 0.
    /// @param n_beta Valence electrons with spin down, >= 0. High-spin O₂ with
    ///        GTH-q6 has (7, 5).
    /// @param atom_guess Sign and relative size of the moment of each atom in
    ///        the starting density; empty for none. It is not a potential.
    /// @throws std::invalid_argument when a count is negative, no electron is
    ///         left, or @p atom_guess is not finite.
    void set_spin(int n_alpha, int n_beta, std::vector<double> atom_guess = {});
    /// @brief Whether the two spin densities are solved separately.
    [[nodiscard]] bool is_uks() const { return spin_.has_value(); }
    /// @brief Spin-up valence electrons of a UKS method; 0 when closed-shell.
    [[nodiscard]] int n_alpha() const { return spin_ ? spin_->n_alpha : 0; }
    /// @brief Spin-down valence electrons of a UKS method; 0 when closed-shell.
    [[nodiscard]] int n_beta() const { return spin_ ? spin_->n_beta : 0; }
    /// @brief Starting moment of each atom (units-free); empty for none.
    [[nodiscard]] const std::vector<double>& atom_spin_guess() const { return atom_spin_guess_; }
    /// @brief Number of electron pairs in a closed shell.
    /// @return Half the electron count from the latest build or solve. Zero
    ///         before the first build, after `set_charge()` until the next
    ///         build or solve, and always for UKS.
    [[nodiscard]] int n_occ() const { return n_occ_; }

    /// @brief Metallic occupation of the bands around the Fermi level. The
    ///        energy is then the Mermin free energy.
    /// @param kind `Smearing::none` (default), `fermi_dirac` or
    ///        `methfessel_paxton`.
    /// @param width_ry Smearing width [Ry], > 0.
    /// @param order Methfessel–Paxton order, >= 1; the other kinds ignore it.
    /// @throws std::invalid_argument for Gaussian smearing or a value outside
    ///         its range.
    void set_smearing(ATV::electronic::Smearing kind, double width_ry = 0.02, int order = 1);
    /// @brief Smearing kind.
    [[nodiscard]] ATV::electronic::Smearing smearing() const { return smearing_; }
    /// @brief Smearing width [Ry].
    [[nodiscard]] double degauss() const { return degauss_; }
    /// @brief Methfessel–Paxton order.
    [[nodiscard]] int mp_order() const { return mp_order_; }

    // ── Brillouin zone ────────────────────────────────────────────────
    /// @brief Sample a regular mesh. The default is Γ alone.
    /// @param mesh Mesh, centering and time-reversal folding. An even axis
    ///        avoids Γ unless the mesh is centered on it.
    /// @throws std::invalid_argument when an axis has less than one point.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief Sample an explicit list, without folding.
    /// @param list Points and relative weights; the weights are normalized.
    /// @throws std::invalid_argument when the list is empty, points and weights
    ///         differ in number, a value is not finite, or the weights add up
    ///         to zero.
    void set_k_points(ATV::electronic::KPointList list);
    /// @brief The sampled k points.
    [[nodiscard]] const KSampling& k_points() const { return k_points_; }
    /// @brief Whether the solve uses complex Bloch orbitals: any sampling but
    ///        the default mesh of one point, or smearing.
    [[nodiscard]] bool uses_kpath() const;

    // ── Hamiltonian ───────────────────────────────────────────────────
    /// @brief The dispersion term. Every model excludes the others.
    /// @param dispersion One model, or `std::monostate` (default) for none.
    /// @throws std::invalid_argument for parameters outside their range.
    void set_dispersion(ATV::gpw::Dispersion dispersion);
    /// @brief Dispersion term (`std::monostate` for none).
    [[nodiscard]] const ATV::gpw::Dispersion& dispersion() const { return dispersion_; }

    /// @brief Dudarev DFT+U.
    /// @param shells One entry per element and shell; empty (default) is off.
    /// @throws std::invalid_argument when U−J or a shell is negative or U−J is
    ///         not finite. With a net Mulliken projector also when the
    ///         projectors differ or a shell appears twice.
    void set_plus_u(std::vector<PlusU> shells);
    /// @brief Dudarev DFT+U shells.
    [[nodiscard]] const std::vector<PlusU>& plus_u() const { return plus_u_; }

    /// @brief Isolated system: Martyna–Tuckerman electrostatics, no images.
    /// @param isolated Default false, a periodic cell.
    /// @param wrap_products Let the tails of products between home-cell
    ///        functions wrap around the cell. No image pairs are added.
    /// @throws std::invalid_argument when a periodic cell asks for wrapping.
    void set_nonperiodic(bool isolated, bool wrap_products = false);
    /// @brief Whether the system is isolated.
    [[nodiscard]] bool nonperiodic() const { return nonperiodic_; }
    /// @brief Whether product tails of an isolated system wrap.
    [[nodiscard]] bool mt_wrap_products() const { return mt_wrap_products_; }

    // ── Discretization ────────────────────────────────────────────────
    /// @brief Density grids below the finest one.
    /// @param levels Number of grids, >= 1. Unset, it is one plus the explicit
    ///        subgrid cutoffs, or four for the constructor without a cutoff.
    /// @param rel_cutoff_ry Cutoff a product with unit exponent needs [Ry]. A
    ///        value <= 0 puts every product on the coarsest grid.
    /// @param progression_factor Ratio of successive cutoffs, > 1.
    /// @param commensurate Halve the points along each axis from grid to grid
    ///        instead; the cutoff ratio is then four.
    /// @throws std::invalid_argument for a value outside its range, or for
    ///         levels that contradict the explicit subgrid cutoffs.
    void set_grid(int levels, double rel_cutoff_ry = 40.0, double progression_factor = 3.0, bool commensurate = false);
    /// @brief Number of density grids.
    [[nodiscard]] int ngrids() const { return ngrids_; }
    /// @brief Cutoff a product with unit exponent needs [Ry].
    [[nodiscard]] double rel_cutoff() const { return rel_cutoff_; }
    /// @brief Ratio of successive grid cutoffs.
    [[nodiscard]] double progression_factor() const { return progression_factor_; }
    /// @brief Whether successive grids halve the points along each axis.
    [[nodiscard]] bool commensurate() const { return commensurate_; }

    /// @brief Where the local short-range part of the GTH potential is
    ///        integrated.
    /// @param on_grid True (default): on the density grid. False: analytically;
    ///        with k points this also screens primitive pairs at √eps and uses
    ///        shared Gaussian product windows for density, potential and bands.
    void set_local_pp_on_grid(bool on_grid);
    /// @brief Whether the local short-range GTH term is on the density grid.
    [[nodiscard]] bool local_pp_on_grid() const { return local_pp_on_grid_; }

    /// @brief Screening of the Gaussian tails.
    /// @param eps Magnitude at which a tail is cut, in (0, 1). Default 1e-8.
    /// @throws std::invalid_argument when @p eps is outside (0, 1).
    void set_eps_default(double eps);
    /// @brief Gaussian tail cutoff.
    [[nodiscard]] double eps_default() const { return eps_default_; }

    /// @brief Smallest overlap eigenvalue of a basis direction that is kept.
    /// @param threshold Eigenvalue (dimensionless), >= 0. Default 1e-8.
    /// @throws std::invalid_argument when @p threshold is not finite and >= 0.
    void set_lindep_threshold(double threshold);
    /// @brief Overlap eigenvalue threshold (dimensionless).
    [[nodiscard]] double lindep_threshold() const { return lindep_threshold_; }

    // ── Stress ────────────────────────────────────────────────────────
    /// @brief Strain step of the central difference at fixed density matrix in
    ///        `calc_stress()`.
    /// @param step Dimensionless, in (0, 0.1). Default 2e-3.
    /// @throws std::invalid_argument when @p step is outside (0, 0.1).
    void set_stress_strain(double step);
    /// @brief Strain step of the stress (dimensionless).
    [[nodiscard]] double stress_strain_h() const { return stress_strain_h_; }

    /// @brief Axes whose diagonal stress is computed; a masked axis reports
    ///        exactly 0. Pair it with the `relax_*` mask of a cell relaxation.
    /// @param axes Mask (x, y, z). Default all.
    /// @throws std::invalid_argument when every axis is masked.
    void set_stress_axes(std::array<bool, 3> axes);
    /// @brief Axes whose diagonal stress is computed.
    [[nodiscard]] const std::array<bool, 3>& stress_axes() const { return stress_axes_; }

  protected:
    /// @brief Check and keep the fixed parameters.
    /// @param levels Density grids before `set_grid`; one more than the
    ///        subgrid cutoffs when not given.
    /// @throws std::invalid_argument for a cutoff that is not finite and > 0,
    ///         subgrid cutoffs that do not descend from it, a functional GPW
    ///         does not evaluate, or two kinds of one element.
    GpwParameters(std::vector<Kind> kinds, double cutoff_ry, xc::XCType xc, std::vector<double> subgrid_cutoffs_ry,
                  std::optional<int> levels = {});
    GpwParameters(const GpwParameters&) = default;
    GpwParameters(GpwParameters&&) = default;
    ~GpwParameters() = default;

    /// @brief Set the net charge of a periodic cell with a uniform compensating background.
    /// @param charge Elementary charges. Positive values remove electrons. Default zero.
    void set_charge(int charge);
    /// @brief Net cell charge before compensation.
    /// @return Signed charge in units of the elementary charge.
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Check the parameters that only make sense together.
    /// @throws std::invalid_argument naming the pair that is not supported.
    void validate_combination() const;

    /// @brief Check that every net Mulliken DFT+U shell exists in the basis.
    /// @throws std::invalid_argument when no atom carries the shell.
    void require_plus_u_shells(const std::vector<internal::GpwAtom>& atoms) const;

    /// @brief Fill paired orbitals or check spin counts against the requested charge.
    /// @param atoms Valence cores of the current Frame.
    /// @param validate_spin Check that the UKS spin sum matches the electron count.
    void derive_occupation(const std::vector<internal::GpwAtom>& atoms, bool validate_spin = false);

    /// @brief Changes when a setter disqualifies earlier results.
    [[nodiscard]] unsigned long revision() const { return revision_; }

  private:
    friend struct internal::GpwDftAccess;

    struct SpinCounts
    {
        int n_alpha;
        int n_beta;
    };

    std::vector<Kind> kinds_;
    std::vector<double> subgrid_cutoffs_ry_;
    double cutoff_ry_;
    xc::XCType xc_;

    double tol_ = 1e-8;
    std::optional<double> residual_tol_;
    int max_iter_ = 100;
    int diis_history_ = 6;
    double mix_beta_ = 0.5;
    double level_shift_ = 0.0;
    bool use_ot_ = false;

    std::optional<SpinCounts> spin_;
    std::vector<double> atom_spin_guess_;
    int charge_ = 0;
    int n_occ_ = 0;
    ATV::electronic::Smearing smearing_ = ATV::electronic::Smearing::none;
    double degauss_ = 0.02;
    int mp_order_ = 1;

    KSampling k_points_;
    ATV::gpw::Dispersion dispersion_;
    std::vector<PlusU> plus_u_;
    bool nonperiodic_ = false;
    bool mt_wrap_products_ = false;

    int ngrids_;
    double rel_cutoff_ = 40.0;
    double progression_factor_ = 3.0;
    bool commensurate_ = false;
    bool local_pp_on_grid_ = true;
    double eps_default_ = 1e-8;
    double lindep_threshold_ = 1e-8;

    double stress_strain_h_ = 2e-3;
    std::array<bool, 3> stress_axes_ = {true, true, true};

    unsigned long revision_ = 0;
};

} // namespace ATV::cpu::gpw
