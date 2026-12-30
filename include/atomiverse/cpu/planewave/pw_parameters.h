/// @file cpu/planewave/pw_parameters.h
/// @brief Parameters of a plane-wave DFT method, shared by both backends.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/k_points.h"
#include "atomiverse/electronic/norm_conserving_potential.h"
#include "atomiverse/electronic/smearing.h"

namespace ATV::cpu::pw
{

/// @brief What `cpu::pw::PW` and `cuda::pw::PW` solve, and how: the base class
///        that gives both the same constructor checks, setters and getters.
///
/// Potentials, cutoff, functional and dispersion are fixed at construction. Every `set_*` checks its values at once. A new value takes
/// effect at the next solve, which never reuses a state of the old values.
class PWParameters
{
  public:
    /// @brief Shared norm-conserving potentials.
    [[nodiscard]] const std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>>& potentials()
        const
    {
        return potentials_;
    }
    /// @brief Wavefunction cutoff [Ry].
    [[nodiscard]] double ecut_ry() const { return ecut_ry_; }
    /// @brief Exchange–correlation functional.
    [[nodiscard]] cpu::xc::XCType xc() const { return xc_; }
    /// @brief Dispersion term (`std::monostate` for none).
    [[nodiscard]] const ATV::pw::Dispersion& dispersion() const { return dispersion_; }

    /// @brief Sample a regular k mesh. The default is Γ alone.
    /// @param mesh Mesh, centering and time-reversal folding, which leaves the
    ///        energy, forces and stress as they are and saves up to half the
    ///        work. Explicit offsets select each axis origin in half steps.
    /// @throws std::invalid_argument for invalid dimensions, offsets or centering.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief The sampled k mesh.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return k_points_; }

    /// @brief SCF convergence threshold.
    ///
    /// The Davidson residual target follows from it:
    /// `internal::band_residual_target(tol)` = 0.1·tol [Ha]. Restricted fixed
    /// occupations use up to three more guard digits. PAW requires both
    /// the Fourier density and on-site density residual norms to pass.
    /// @param tol L2 norm of the density change (dimensionless), > 0. Default 1e-6.
    /// @throws std::invalid_argument when @p tol is not finite and > 0.
    void set_convergence(double tol);
    /// @brief SCF tolerance on the density-change L2 norm (dimensionless).
    [[nodiscard]] double tol() const { return tol_; }

    /// @brief Cap on the SCF iterations.
    /// @param max_iter Iterations, >= 1. Default 50.
    /// @throws std::invalid_argument when @p max_iter < 1.
    void set_max_iter(int max_iter);
    /// @brief Maximum SCF iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Pulay density mixing. Collinear spin channels share one history.
    /// @param fraction Mixed part of the density residual (dimensionless), > 0. Default 0.7.
    /// @param history Densities kept, >= 1. DFPT uses it for each response.
    /// @throws std::invalid_argument for a value outside its range.
    void set_mixing(double fraction, int history = 5);
    /// @brief Pulay mixing fraction (dimensionless).
    [[nodiscard]] double mix_beta() const { return mix_beta_; }
    /// @brief Pulay history window.
    [[nodiscard]] int pulay_depth() const { return pulay_depth_; }

    /// @brief Restricted (default) or collinear spin-polarized Kohn–Sham.
    /// @param polarized Solve the spin-up and spin-down densities separately.
    /// @param multiplicity 2S+1. Unset, it is the lowest value that the
    ///        electron count allows: 1 for an even count, 2 for an odd one.
    ///        Fixed occupations keep N↑−N↓ = multiplicity−1. Smearing only
    ///        seeds the first spin split with it.
    /// @throws std::invalid_argument when @p multiplicity < 1, or > 1 without
    ///         spin polarization, or when PAW is asked to polarize.
    void set_spin(bool polarized, std::optional<int> multiplicity = {});
    /// @brief Whether the two spin densities are solved separately.
    [[nodiscard]] bool spin_polarized() const { return spin_polarized_; }
    /// @brief Requested spin multiplicity; empty when the electron count decides.
    [[nodiscard]] std::optional<int> multiplicity() const { return multiplicity_; }

    /// @brief Occupation of the bands around the Fermi level.
    /// @param kind PAW and TS accept only fixed or Fermi–Dirac occupations.
    ///        `Smearing::none` (default) keeps fixed occupations. With
    ///        spin, both channels share one chemical potential.
    /// @param width_ry Smearing width [Ry], > 0.
    /// @param order Methfessel–Paxton order, >= 1; the other kinds ignore it.
    /// @throws std::invalid_argument for a value outside its range.
    void set_smearing(ATV::electronic::Smearing kind, double width_ry = 0.02, int order = 1);
    /// @brief Smearing kind.
    [[nodiscard]] ATV::electronic::Smearing smearing() const { return smearing_; }
    /// @brief Smearing width [Ry].
    [[nodiscard]] double degauss() const { return degauss_; }
    /// @brief Methfessel–Paxton order.
    [[nodiscard]] int mp_order() const { return mp_order_; }

    /// @brief Empty bands of a smeared calculation.
    /// @param count Bands beyond ceil(n_e/2), per spin channel when collinear,
    ///        >= 0. Default 4. Fixed occupations ignore it.
    /// @throws std::invalid_argument when @p count < 0.
    void set_extra_bands(int count);
    /// @brief Bands beyond ceil(n_e/2) when smearing is on.
    [[nodiscard]] int extra_bands() const { return extra_bands_; }

    /// @brief FFT grid of the density and of the XC quadrature. Without this
    ///        call the cutoff gives the grid, padded for XC.
    /// @param points Even point counts along x, y, z. Each must reach the automatic
    ///        grid for norm-conserving potentials. For PAW the minimum per axis
    ///        is 2(1 + max |h|) over retained density indices h on that axis.
    ///        The solve checks these cell-dependent bounds.
    /// @throws std::invalid_argument when a count is not even and > 0.
    void set_grid(std::array<int, 3> points);
    /// @brief Explicit FFT grid; empty when the cutoff decides.
    [[nodiscard]] const std::optional<std::array<int, 3>>& fft_grid() const { return fft_grid_; }

    PWParameters& operator=(const PWParameters&) = delete;
    PWParameters& operator=(PWParameters&&) = delete;

  protected:
    /// @brief Check and keep the fixed parameters.
    /// @param owner Class name for the error messages.
    /// @throws std::invalid_argument for ecut_ry <= 0, a missing or null
    ///         potential, D3 or TS with a functional other than PBE, or
    ///         invalid D2 parameters.
    PWParameters(const char* owner,
                 std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>> potentials,
                 double ecut_ry, cpu::xc::XCType xc, ATV::pw::Dispersion dispersion);
    PWParameters(const char* owner, double ecut_ry, cpu::xc::XCType xc, ATV::pw::Dispersion dispersion);
    PWParameters(const PWParameters&) = default;
    PWParameters(PWParameters&&) = default;
    ~PWParameters() = default;

  private:
    std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>> potentials_;
    double ecut_ry_;
    cpu::xc::XCType xc_;
    ATV::pw::Dispersion dispersion_;

    ATV::electronic::MonkhorstPack k_points_;
    double tol_ = 1e-6;
    int max_iter_ = 50;
    double mix_beta_ = 0.7;
    int pulay_depth_ = 5;
    bool spin_polarized_ = false;
    std::optional<int> multiplicity_;
    ATV::electronic::Smearing smearing_ = ATV::electronic::Smearing::none;
    double degauss_ = 0.02;
    int mp_order_ = 1;
    int extra_bands_ = 4;
    std::optional<std::array<int, 3>> fft_grid_;
};

} // namespace ATV::cpu::pw
