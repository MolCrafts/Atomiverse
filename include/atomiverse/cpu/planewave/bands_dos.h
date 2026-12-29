/// @file cpu/planewave/bands_dos.h
/// @brief Band structure and density-of-states post-processing (CPU PW).
///
/// After a self-consistent density is obtained from `cpu::pw::PW`,
/// non-self-consistent diagonalization on a frozen \(V_\mathrm{eff}\) yields
/// \(\varepsilon_n(\mathbf{k})\) (bands) and a Gaussian-broadened DOS.
/// The `set_*` functions of `Bands` / `Dos` tune the spectrum.
///
/// @code
///   cpu::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("Si.upf")}, /*ecut_ry=*/15.0,
///                  cpu::xc::XCType::LSDA};
///   pw.set_k_points({{2, 2, 2}, /*gamma_centered=*/true});
///
///   cpu::pw::Bands bands;
///   bands.set_n_bands(8);
///   bands.set_diamond_path(4);
///   auto br = bands.compute(pw, frame);   // gap_ry, eigenvalues_ry
///
///   // Collinear spin, pw.set_spin(true): br.nspin == 2 and
///   // br.eigenvalues_beta_ry holds spin-down.
///
///   // Metallic occupations, pw.set_smearing(...): SCF free-energy density,
///   // then NSCF path; br.e_fermi_ry. Both together: shared μ, free M.
///
///   cpu::pw::Dos dos;
///   dos.set_k_points({{4, 4, 4}, /*gamma_centered=*/true});
///   dos.set_n_bands(8);
///   dos.set_broadening(0.05);
///   auto dr = dos.compute(pw, frame);     // dos, n_elec_to_vbm
///
///   // Smearing: the integral is then to E_F (dr.e_fermi_ry).
///   // Collinear spin: total D = Dα + Dβ (spin-orbital weight 1), and the
///   // integral is to the joint VBM.
/// @endcode
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::pw
{

/// @brief Result of a band-structure (NSCF path) calculation.
struct BandsResult
{
    /// Fractional k-points used for the path (same order as eigenvalues).
    std::vector<std::array<double, 3>> kfrac;
    /// Eigenvalues \(\varepsilon_n(\mathbf{k})\) [Ry], layout `[ik][ib]`.
    /// Restricted: sole channel. Collinear spin: **spin-up** (\(\alpha\)).
    std::vector<std::vector<double>> eigenvalues_ry;
    /// Spin-down eigenvalues [Ry] when `nspin == 2`; empty when restricted.
    std::vector<std::vector<double>> eigenvalues_beta_ry;
    /// 1 = restricted (closed-shell); 2 = collinear spin-polarized.
    int nspin = 1;
    /// \(N_\uparrow - N_\downarrow\) (SCF value; 0 when restricted).
    double magnetization = 0;
    double e_vbm_ry = 0; ///< Valence-band maximum [Ry].
    double e_cbm_ry = 0; ///< Conduction-band minimum [Ry].
    double gap_ry = 0;   ///< \(E_\mathrm{cbm}-E_\mathrm{vbm}\) [Ry].
    int vbm_k = 0;       ///< k-index of VBM.
    int cbm_k = 0;       ///< k-index of CBM.
    int vbm_band = -1;   ///< Zero-based VBM band or -1 if no gap was evaluated.
    int cbm_band = -1;   ///< Zero-based CBM band or -1 if no gap was evaluated.
    /// Spin channel of VBM/CBM (0=α, 1=β); 0 when restricted.
    int vbm_spin = 0;
    int cbm_spin = 0;
    bool scf_converged = false; ///< Whether the preceding SCF converged.
    /// SCF total / free energy \(F\) including D2 or D3 [Ry].
    double energy_ry = 0;
    /// @brief Fermi level [Ry] from metallic SCF (0 if fixed occupations).
    ///        Path is not a BZ mesh — \(\mu\) is the SCF value, not re-binned
    ///        from path k-weights.
    double e_fermi_ry = 0;
};

/// @brief Result of a Gaussian-broadened density of states.
struct DosResult
{
    std::vector<double> energy_ry; ///< Bin centres [Ry].
    /// DOS \(D(E)\) [states / Ry / cell]. Restricted: each band carries
    /// spin degeneracy 2. Collinear: total \(D = D_\alpha + D_\beta\) with
    /// spin-orbital weight 1.
    std::vector<double> dos;
    /// Spin-up \(D_\alpha(E)\) when `nspin == 2`; empty when restricted.
    std::vector<double> dos_alpha;
    /// Spin-down \(D_\beta(E)\) when `nspin == 2`; empty when restricted.
    std::vector<double> dos_beta;
    /// 1 = restricted; 2 = collinear spin-polarized.
    int nspin = 1;
    /// \(N_\uparrow - N_\downarrow\) (SCF value; 0 when restricted).
    double magnetization = 0;
    /// Occupied DOS integral \(\int_{-\infty}^{E_\ast} D(E)\,dE\)
    /// (target \(\approx n_e\)). For fixed occupations \(E_\ast=E_\mathrm{vbm}\);
    /// for metallic smearing \(E_\ast=E_F\) (`e_fermi_ry`).
    double n_elec_to_vbm = 0;
    double e_vbm_ry = 0;   ///< Valence-band maximum [Ry] (fixed-occ / gapped).
    double e_cbm_ry = 0;   ///< Conduction-band minimum [Ry].
    double gap_ry = 0;     ///< \(E_\mathrm{cbm}-E_\mathrm{vbm}\) [Ry] (0 if no empty).
    double e_fermi_ry = 0; ///< Fermi level [Ry] (0 if fixed occupations).
    bool scf_converged = false;
    /// @brief SCF free energy \(F\) (smear) or total energy [Ry].
    double scf_energy_ry = 0;
};

/// @brief High-symmetry-path band structure (NSCF on frozen \(V_\mathrm{eff}\)).
///
/// The SCF uses the parameters of `method` (`ecut_ry`, `k_points`, `xc`, …).
/// The path is `set_diamond_path(4)` unless a `set_*path` changes it.
///
/// **Collinear spin** (`PW::set_spin`): fixed-occupation SCF with
/// \(N_\uparrow,N_\downarrow\) from `multiplicity`, then per-spin NSCF on
/// frozen \(V_{\mathrm{eff},\sigma}\).
///
/// **Metallic occupations** (restricted): `PW::set_smearing` runs
/// fractional-occupation SCF, freezes \(V_\mathrm{eff}\), NSCF on the path,
/// and reports SCF \(E_F\) on `BandsResult::e_fermi_ry`.
///
/// **Collinear spin + metallic smear** (product): both flags together use
/// a shared chemical potential over spin-orbitals (same as `PW::calc_energy`),
/// free \(M\), free energy \(F\), then per-spin NSCF. Path gap reporting
/// uses the integer-fill seed from `multiplicity` when empty states exist.
class Bands
{
  public:
    /// @brief Bands along the diamond path with 8 bands per spin channel.
    Bands() { set_diamond_path(); }

    /// @brief Bands to diagonalize per spin channel (valence + conduction).
    /// @param count At least 2 and the occupied bands of one channel (checked
    ///        by `compute`). Default 8: silicon has 4 occupied bands. A gap
    ///        needs at least one empty band.
    /// @throws std::invalid_argument when @p count < 2.
    void set_n_bands(int count);
    /// @brief Bands diagonalized per spin channel.
    [[nodiscard]] int n_bands() const { return n_bands_; }

    /// @brief Follow explicit k-points.
    /// @param kfrac Fractional (crystal) k-points, at least one.
    /// @throws std::invalid_argument when @p kfrac is empty.
    void set_path(std::vector<std::array<double, 3>> kfrac);
    /// @brief FCC/diamond high-symmetry path Γ–X–W–L–Γ–K.
    /// @param n_seg Number of samples per segment (including endpoints once), >= 2.
    /// @throws std::invalid_argument when @p n_seg < 2.
    void set_diamond_path(int n_seg = 4);
    /// @brief Fractional k-points of the path.
    [[nodiscard]] const std::vector<std::array<double, 3>>& kfrac() const { return kfrac_; }

    /// @brief SCF + NSCF bands for the geometry in `frame`.
    /// @param method Plane-wave method, not changed. Its smearing and spin
    ///               settings are honored and may be combined.
    /// @param frame  Atom positions [Å], types (Z), simulation cell.
    /// @return Owned `BandsResult` with eigenvalues [Ry], gap, optional \(E_F\).
    [[nodiscard]] BandsResult compute(const PW& method, const cpu::Frame& frame) const;

  private:
    int n_bands_ = 8;
    std::vector<std::array<double, 3>> kfrac_;
};

/// @brief Gaussian-broadened DOS from denser Monkhorst–Pack eigenvalues.
///
/// Fixed occupations: integer-fill SCF;
/// occupied integral is to VBM. Metallic smearing (`fermi_dirac` /
/// `methfessel_paxton` / `gaussian`): fractional occupations; \(\mu\) is
/// recomputed on the DOS mesh and the integral is to \(E_F\).
///
/// **Collinear spin** (`PW::set_spin`): fixed-occupation SCF with
/// \(N_\uparrow,N_\downarrow\) from `multiplicity`, then per-spin NSCF on
/// frozen \(V_{\mathrm{eff},\sigma}\). Occupied integral is to joint VBM.
///
/// **Collinear spin + metallic smear**: converge both spin densities with a shared
/// chemical potential and free magnetization. Freeze each spin potential,
/// recompute the shared \(\mu\) on the DOS mesh and integrate the total
/// \(D\) to this mesh Fermi level.
class Dos
{
  public:
    /// @brief k points of the DOS, independent of the SCF mesh.
    /// @param mesh Mesh. Default 4×4×4 with Γ, one point of each pair ±k.
    /// @throws std::invalid_argument when an axis has less than one point.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief Mesh of the DOS.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return k_points_; }

    /// @brief Bands per k-point (must cover valence + some conduction).
    /// @param count >= 2. Default 8.
    /// @throws std::invalid_argument when @p count < 2.
    void set_n_bands(int count);
    /// @brief Bands per k-point.
    [[nodiscard]] int n_bands() const { return n_bands_; }

    /// @brief Gaussian broadening of each level.
    /// @param sigma_ry Width [Ry], > 0. Default 0.05.
    /// @throws std::invalid_argument when @p sigma_ry is not finite and > 0.
    void set_broadening(double sigma_ry);
    /// @brief Gaussian broadening width [Ry].
    [[nodiscard]] double sigma_ry() const { return sigma_ry_; }

    /// @brief Energy axis of \(D(E)\).
    /// @param n_bins Number of bins, >= 2. Default 200.
    /// @param window_ry Lowest and highest energy [Ry]. Unset, the window
    ///        reaches four widths beyond the lowest and the highest level.
    /// @throws std::invalid_argument for a bin count or a window outside its range.
    void set_energy_axis(int n_bins, std::optional<std::array<double, 2>> window_ry = {});
    /// @brief Number of energy bins.
    [[nodiscard]] int n_bins() const { return n_bins_; }
    /// @brief Energy window [Ry]; empty when the levels decide.
    [[nodiscard]] const std::optional<std::array<double, 2>>& window_ry() const { return window_ry_; }

    /// @brief SCF on the mesh of `method` + denser-mesh NSCF + Gaussian DOS.
    /// @param method Plane-wave method, not changed. Its smearing and spin
    ///               settings are honored and may be combined.
    /// @param frame  Geometry [Å].
    /// @return Owned `DosResult`.
    [[nodiscard]] DosResult compute(const PW& method, const cpu::Frame& frame) const;

  private:
    ATV::electronic::MonkhorstPack k_points_{{4, 4, 4}, /*gamma_centered=*/true, /*time_reversal=*/true};
    int n_bands_ = 8;
    double sigma_ry_ = 0.05;
    int n_bins_ = 200;
    std::optional<std::array<double, 2>> window_ry_;
};

} // namespace ATV::cpu::pw
