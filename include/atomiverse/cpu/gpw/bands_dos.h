/// @file cpu/gpw/bands_dos.h
/// @brief Band-structure and density-of-states post-processing on GPW.
///
/// **Bands** — after multi-k closed-shell SCF on `cpu::gpw::GpwDft`, non-
/// self-consistent diagonalization of
/// \(H_k = T_k + V_\mathrm{nl}^k + V^k[V_\mathrm{eff}]\) on a high-symmetry
/// fractional path yields \(\varepsilon_n(\mathbf{k})\) (Hartree).
///
/// **Dos** — Gaussian-broadened \(D(E)\) from multi-k Bloch eigenvalues on the
/// SCF mesh.
///
#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "atomiverse/cpu/electronic/spectrum.h"
#include "atomiverse/cpu/gpw/gpw.h"

namespace ATV::cpu::gpw
{

/// @brief Result of a GPW band-structure (NSCF path) calculation.
struct BandsResult
{
    /// Fractional k-points used for the path (same order as eigenvalues).
    std::vector<std::array<double, 3>> kfrac;
    /// Eigenvalues \(\varepsilon_n(\mathbf{k})\) [Hartree], layout `[ik][ib]`.
    /// RKS: closed-shell channel. UKS: α channel (β in `eigenvalues_beta_ha`).
    std::vector<std::vector<double>> eigenvalues_ha;
    /// UKS β eigenvalues [Hartree], layout `[ik][ib]` (empty for RKS).
    std::vector<std::vector<double>> eigenvalues_beta_ha;
    /// 1 = restricted (RKS); 2 = collinear spin-polarized (UKS).
    int nspin = 1;
    double e_vbm_ha = 0; ///< Valence-band maximum [Hartree] (fixed-occ).
    double e_cbm_ha = 0; ///< Conduction-band minimum [Hartree] (fixed-occ).
    double gap_ha = 0;   ///< \(E_\mathrm{cbm}-E_\mathrm{vbm}\) [Hartree] (0 if metallic).
    int vbm_k = 0;       ///< k-index of VBM on the path.
    int cbm_k = 0;       ///< k-index of CBM (-1 if occupied only).
    int vbm_band = 0;    ///< Band index of VBM (0-based).
    int cbm_band = 0;    ///< Band index of CBM (0-based, -1 if occupied only).
    /// @brief SCF Fermi level [Hartree] when metallic smear is on (0 if fixed occ).
    double e_fermi_ha = 0;
    bool scf_converged = false; ///< Whether the preceding SCF converged.
    /// @brief SCF free energy \(F\) (smear) or total energy [Hartree].
    double energy_ha = 0;
};

/// @brief High-symmetry-path band structure (NSCF on frozen GPW \(V_\mathrm{eff}\)).
///
/// The SCF is that of the method, with its k points, spin and smearing.
///
/// Product paths:
/// - closed-shell RKS, fixed integer occupations (`reg_gpw-bands-si`)
/// - collinear UKS multi-k, frozen dual \(V_{\mathrm{eff}}^\sigma\)
///   (`reg_gpw-bands-uks`)
/// - metallic FD/MP smear, frozen \(V_{\mathrm{eff}}\) + report \(E_F\)
///   (`reg_gpw-bands-metallic`)
///
/// D2 depends only on geometry. Its correction contributes to the SCF total
/// in `BandsResult::energy_ha` without changing the frozen band Hamiltonian.
/// Bands rejects other dispersion models, multigrid, nonperiodic cells and DFT+U.
class Bands
{
  public:
    /// @brief Bands along the diamond path, the 12 lowest at each point.
    Bands() { set_diamond_path(); }

    /// @brief Lowest bands to report at each k point. GPW diagonalizes the
    ///        full AO spectrum, so this only shortens the report.
    /// @param count At least 2 and the occupied bands of one channel (checked
    ///        by `compute`). Default 12. A gap needs one empty band.
    /// @throws std::invalid_argument when @p count < 2.
    void set_n_bands(int count);
    /// @brief Bands reported at each k point.
    [[nodiscard]] int n_bands() const { return n_bands_; }

    /// @brief Follow explicit k points.
    /// @param kfrac Fractional (crystal) k points, at least one.
    /// @throws std::invalid_argument when @p kfrac is empty or not finite.
    void set_path(std::vector<std::array<double, 3>> kfrac);
    /// @brief FCC/diamond high-symmetry path Γ–X–W–L–Γ–K (fractional of the
    ///        simulation cell reciprocal lattice).
    /// @param n_seg Number of samples per segment (including endpoints once), >= 2.
    /// @throws std::invalid_argument when @p n_seg < 2.
    void set_diamond_path(int n_seg = 4);
    /// @brief Fractional k points of the path.
    [[nodiscard]] const std::vector<std::array<double, 3>>& kfrac() const { return kfrac_; }

    /// @brief Multi-k SCF + NSCF bands for the geometry in `frame`.
    ///
    /// @param method GPW DFT method (`build()` already done; k-mesh / list
    ///               used for the SCF density; not mutated).
    /// @param frame  Geometry (positions [Å], Z, orthorhombic box [Å]); the
    ///               SCF energy [eV] is written to `frame.meta[kEnergy]`.
    /// @return Owned `BandsResult` with eigenvalues [Hartree] and gap / \(E_F\).
    /// @throws std::logic_error when `method` was not `build()`'d.
    /// @throws std::invalid_argument for multigrid, nonperiodic cells, DFT+U,
    ///         dispersion models other than D2 or insufficient `n_bands`.
    [[nodiscard]] BandsResult compute(GpwDft& method, Frame& frame) const;

  private:
    int n_bands_ = 12;
    std::vector<std::array<double, 3>> kfrac_;
};

/// @brief Result of a Gaussian-broadened multi-k density of states (GPW).
struct DosResult
{
    /// Bin centres [Hartree].
    std::vector<double> energy_ha;
    /// DOS \(D(E)\) [states / Ha / cell]. Restricted: each band carries
    /// spin degeneracy 2. Collinear: total \(D = D_\alpha + D_\beta\) with
    /// spin-orbital weight 1 (when UKS path is used).
    std::vector<double> dos;
    /// Spin-up \(D_\alpha(E)\) when `nspin == 2`; empty when restricted.
    std::vector<double> dos_alpha;
    /// Spin-down \(D_\beta(E)\) when `nspin == 2`; empty when restricted.
    std::vector<double> dos_beta;
    /// 1 = restricted (RKS); 2 = collinear spin-polarized (UKS).
    int nspin = 1;
    /// Occupied DOS integral \(\int_{-\infty}^{E_\ast} D(E)\,dE\)
    /// (target \(\approx n_e\)). Fixed occupations: \(E_\ast=E_\mathrm{vbm}\);
    /// metallic smearing: \(E_\ast=E_F\) (`e_fermi_ha`).
    double n_elec_to_vbm = 0;
    double e_vbm_ha = 0;   ///< Valence-band maximum [Ha] (fixed-occ / gapped).
    double e_cbm_ha = 0;   ///< Conduction-band minimum [Ha].
    double gap_ha = 0;     ///< \(E_\mathrm{cbm}-E_\mathrm{vbm}\) [Ha] (0 if no empty).
    double e_fermi_ha = 0; ///< Fermi level [Ha] (0 if fixed occupations).
    bool scf_converged = false;
    /// @brief SCF free energy \(F\) (smear) or total energy [Ha].
    double scf_energy_ha = 0;
    /// @brief Number of k-points in the DOS mesh (after TR fold if on).
    int n_kpts = 0;
    /// @brief Maximum number of retained bands at any k point after the cap.
    int n_bands = 0;
    /// Retained levels [Ha], indexed by spin, k, band. Rows can differ in length.
    std::vector<std::vector<std::vector<double>>> eigenvalues_ha;
    /// Normalized weights in the order of the SCF mesh.
    std::vector<double> k_weights;
    /// Projected channels (atomic number, angular momentum), in first AO order.
    std::vector<std::array<int, 2>> shell_channels;
    /// Dimensionless Löwdin populations [spin][k][band][channel], without occupations or k weights.
    std::vector<std::vector<std::vector<std::vector<double>>>> shell_weights;
    /// Projected densities [states/Ha/cell] indexed by spin, channel, bin. Empty unless requested.
    std::vector<std::vector<std::vector<double>>> shell_dos;
};

/// @brief Gaussian-broadened DOS from multi-k GPW eigenvalues.
///
/// The SCF of the method on the mesh of this object supplies
/// \(\varepsilon_{nk}\); there is no denser NSCF mesh.
///
/// Fixed occupations: integer-fill SCF;
/// occupied integral is to VBM. Metallic smearing: free-energy SCF;
/// integral is to SCF \(E_F\) (product pin: `reg_gpw-dos-metallic`).
///
/// **Scope:** closed-shell RKS multi-k (fixed-occ `reg_gpw-dos-si`; metallic
/// FD `reg_gpw-dos-metallic`) and collinear UKS multi-k when `method.is_uks()`
/// fills per-spin channels (g=1; `reg_gpw-dos-uks`).
class Dos
{
  public:
    /// @brief k points of the SCF and the DOS.
    /// @param mesh Mesh given to the method by `compute`. Default 2×2×2.
    ///        `std::nullopt` keeps the k points of the method.
    /// @throws std::invalid_argument when an axis has less than one point.
    void set_k_points(std::optional<ATV::electronic::MonkhorstPack> mesh);
    /// @brief Mesh given to the method; empty when the method keeps its own.
    [[nodiscard]] const std::optional<ATV::electronic::MonkhorstPack>& k_points() const { return k_points_; }

    /// @brief Lowest bands per k point that enter \(D(E)\).
    /// @param count >= 1, or `std::nullopt` (default) for the full AO spectrum.
    /// @throws std::invalid_argument when @p count < 1.
    void set_n_bands(std::optional<int> count);
    /// @brief Bands per k point; empty for the full spectrum.
    [[nodiscard]] std::optional<int> n_bands() const { return n_bands_; }

    /// @brief Resolve the DOS by element and angular momentum using symmetric Löwdin weights.
    /// @param enabled Project converged orbitals on the SCF mesh (default false).
    void set_shell_projection(bool enabled) { shell_projection_ = enabled; }
    /// @brief Whether to return shell weights and projected curves.
    /// @return True when shell projection is requested.
    [[nodiscard]] bool shell_projection() const { return shell_projection_; }

    /// @brief Gaussian broadening of each level.
    /// @param sigma_ha Width [Hartree], > 0. Default 0.025.
    /// @throws std::invalid_argument when @p sigma_ha is not finite and > 0.
    void set_broadening(double sigma_ha);
    /// @brief Gaussian broadening width [Hartree].
    [[nodiscard]] double sigma_ha() const { return sigma_ha_; }

    /// @brief Energy axis of \(D(E)\).
    /// @param n_bins Number of bins, >= 2. Default 200.
    /// @param window_ha Lowest and highest energy [Hartree]. Unset, the window
    ///        reaches four widths beyond the lowest and the highest level.
    /// @throws std::invalid_argument for a bin count or a window outside its range.
    void set_energy_axis(int n_bins, std::optional<std::array<double, 2>> window_ha = {});
    /// @brief Number of energy bins.
    [[nodiscard]] int n_bins() const { return n_bins_; }
    /// @brief Energy window [Hartree]; empty when the levels decide.
    [[nodiscard]] const std::optional<std::array<double, 2>>& window_ha() const { return window_ha_; }

    /// @brief Multi-k SCF + Gaussian DOS for the geometry in `frame`.
    ///
    /// @param method GPW DFT method (`build()` already done). It keeps the
    ///               mesh of this object when the call succeeds.
    /// @param frame  Geometry (positions [Å], Z, orthorhombic box [Å]); the
    ///               SCF energy [eV] is written to `frame.meta[kEnergy]`.
    /// @return Owned `DosResult` (energies [Ha]).
    /// @throws std::invalid_argument on bad parameters or non multi-k result.
    /// @throws std::logic_error if `method` was not built.
    /// @throws std::runtime_error if shell projection is requested and SCF failed to converge.
    [[nodiscard]] DosResult compute(GpwDft& method, Frame& frame) const;

  private:
    std::optional<ATV::electronic::MonkhorstPack> k_points_{std::in_place, std::array{2, 2, 2}};
    std::optional<int> n_bands_;
    bool shell_projection_ = false;
    double sigma_ha_ = 0.025;
    int n_bins_ = 200;
    std::optional<std::array<double, 2>> window_ha_;
};

} // namespace ATV::cpu::gpw
