/// @file cpu/scf/kuhf.h
/// @brief k-point unrestricted Hartree–Fock on a periodic cell.
///
/// The SCF loop is `cpu::Driver<scf::Phase>` (`fock → mix → diagonalize →
/// density →
/// check`), the same preset shape as `cpu::md::MD` and `cpu::scf::KRHF`. `J =
/// Ja+Jb` and `vhf = J−K` per spin; DIIS is off. It is not a `MeanFieldMethod`
/// (that class stays molecular / Γ).
///
/// `calc_energy(Frame&)` overwrites `kEnergy` [eV]. `energy()` returns Hartree.
/// Integer occupations support stationary fixed-cell nuclear derivatives.
#pragma once

#include <array>
#include <memory>
#include <optional>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/hf.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/electronic/energy_result.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::scf
{

/// @brief Unrestricted Hartree–Fock with Monkhorst–Pack k-point sampling.
///
/// All-electron FFT Coulomb and exchange for s and p Gaussians on a
/// periodic `Frame.box`. Higher angular momenta are unsupported.
/// `n_alpha` and `n_beta` are the electron counts across the whole mesh, not a
/// per-k copy: the spin `n_alpha - n_beta` does not scale with the number of
/// k-points.
class KUHF : public cpu::Driver<ATV::scf::Phase>, public HF
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set.
    [[nodiscard]] BasisSet basis() const { return basis_; }
    /// @brief Set the k points (default Γ). A change invalidates the last solve.
    /// @param mesh Uniform mesh. The exchange couples every pair of its points,
    ///        so `time_reversal` must be false. An even axis avoids Γ unless
    ///        the mesh is centered on it. A list of points is not accepted:
    ///        the Ewald correction of the exchange needs a uniform mesh.
    /// @throws std::invalid_argument for a folded mesh, a nonpositive axis or
    ///         a k-point pair grid that exceeds the index range.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief Fix the FFT quadrature. A change invalidates the last solve.
    /// @param mesh Positive odd point counts along x, y and z.
    /// @throws std::invalid_argument for invalid dimensions or a grid that
    ///         exceeds the index range with the current k points.
    void set_fft_mesh(std::array<int, 3> mesh);
    /// @brief Requested FFT grid, absent when estimated from the primitive exponents.
    [[nodiscard]] std::optional<std::array<int, 3>> fft_mesh() const { return fft_mesh_; }
    /// @brief The sampled k mesh.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return k_points_; }
    /// @brief α electrons across the k-mesh (`KUHF.nelec` first entry).
    [[nodiscard]] int n_alpha() const { return n_alpha_; }
    /// @brief β electrons across the k-mesh (`KUHF.nelec` second entry).
    [[nodiscard]] int n_beta() const { return n_beta_; }
    /// @brief Cell charge [e]. Electrons per mesh =
    ///        `(ΣZ)*nk − charge`, which `n_alpha + n_beta` must match.
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief |ΔE| convergence threshold [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Maximum SCF iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Construct k-point UHF.
    /// @param basis_in Gaussian basis (s and p functions).
    /// @param n_alpha_in α electrons across the mesh.
    /// @param n_beta_in β electrons across the mesh.
    /// @param charge_in Cell charge [e].
    /// @param tol_in Energy change threshold [Hartree].
    /// @param max_iter_in Iteration cap.
    KUHF(BasisSet basis_in, int n_alpha_in, int n_beta_in, int charge_in = 0, double tol_in = 1e-9,
         int max_iter_in = 40);

    /// @brief Release a live SCF workspace. Defined in the .cpp where the
    ///        stage loop is complete.
    ~KUHF() override;

    /// @brief Move. Stage pointers address a heap loop and stay valid.
    KUHF(KUHF&& /*other*/) noexcept;
    KUHF& operator=(KUHF&&) = delete;
    KUHF(const KUHF&) = delete;
    KUHF& operator=(const KUHF&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Analytic forces require integer filling.
    bool provides_force() const override { return true; }

    /// @brief Whole-cell evaluator: every atom on the rank.
    bool requires_full_frame() const override { return true; }

    /// @brief Nested budget is the SCF iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter_; }

    /// @brief One SCF on the parent's Runtime. Accumulates `kEnergy` [eV].
    /// @param ctx Parent context. Loop status is restored on exit.
    /// @param frame Parent frame.
    /// @param budget SCF iterations; `<= 0` uses `max_iter()`.
    /// @return Iterations executed.
    BigInt run_nested_erased(cpu::Context& ctx, cpu::Frame& frame, BigInt budget) override;

    /// @brief Drop a cycle left open when a nested solve is interrupted.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Run SCF. Overwrites `kEnergy` and `kEnergyElectronic` [eV].
    /// @param frame Three-dimensional periodic cell (including tilted cells), positions [Å],
    ///              and species in `kAtom_atomic_number`.
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(Frame& frame);

    /// @brief Run SCF without writing the Frame.
    /// @param frame Read-only three-dimensional periodic cell, including tilted cells.
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame);

    /// @brief Compute fixed-cell analytic forces at integer occupation.
    /// @param frame Geometry and cell. Energy and force columns are overwritten in Frame units.
    /// @return Forces [eV/Å] and total cell energy [eV].
    GradientResult calc_forces(Frame& frame);
    /// @brief Mechanical stress at fixed fractional coordinates, k mesh and FFT dimensions.
    /// @param frame Periodic geometry. Overwrites energy and extensive stress in Frame units.
    /// @return xx, yy, zz, xy, xz, yz in Frame pressure units (default eV/Å³).
    /// @throws std::runtime_error if the integer-occupation solve fails to converge.
    std::array<double, 6> calc_stress(Frame& frame);

    /// @brief Last converged total energy [Hartree].
    /// @return Total energy [Hartree], nuclear repulsion included.
    double energy() const { return energy_ha_; }

    /// @brief SCF iterations of the last converged `calc_energy`.
    /// @return Iteration count [dimensionless].
    int iterations() const { return iterations_; }

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    void invalidate_result();
    struct Loop;
    enum class Write
    {
        None,
        Overwrite,
        Stress,
        Accumulate
    };

    /// @brief Standalone SCF on this driver's Runtime.
    /// @param frame Geometry in. Energy [eV] is written when `write` says so.
    /// @param forces Optional force result destination.
    /// @param write `Overwrite`, `Stress` or `None`.
    void solve(Frame& frame, Write write, GradientResult* forces = nullptr);

    /// @brief Store the converged energy [Hartree] and write [eV] when asked.
    /// @param frame Energy destination.
    /// @param executed Iterations the driver walked.
    /// @param cap Iteration cap named in the failure [dimensionless].
    /// @param forces Optional force result destination.
    /// @param write How the total energy meets the Frame.
    /// @throws std::runtime_error when the criterion did not accept the solve.
    void commit(Frame& frame, int executed, int cap, Write write, GradientResult* forces);

    std::optional<std::array<int, 3>> fft_mesh_;
    BasisSet basis_;
    ATV::electronic::MonkhorstPack k_points_{{1, 1, 1}, /*gamma_centered=*/false, /*time_reversal=*/false};
    int n_alpha_;
    int n_beta_;
    int charge_;
    double tol_;
    int max_iter_;
    std::unique_ptr<Loop> loop_;
    double energy_ha_ = 0.0;
    int iterations_ = 0;
};

} // namespace ATV::cpu::scf
