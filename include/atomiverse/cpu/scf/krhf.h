/// @file cpu/scf/krhf.h
/// @brief k-point restricted Hartree–Fock on a periodic cell.
///
/// The SCF loop is `cpu::Driver<scf::Phase>`
/// (`fock → mix → diagonalize → density → check`), the same preset shape as
/// `cpu::md::MD`. DIIS is off. It is not a `MeanFieldMethod` (that class stays
/// molecular / Γ).
///
/// `calc_energy(Frame&)` overwrites `kEnergy` [eV]. `energy()` returns Hartree.
/// Integer occupations support stationary fixed-cell nuclear derivatives.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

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

/// @brief Restricted Hartree–Fock with Monkhorst–Pack k-point sampling.
///
/// All-electron FFT Coulomb and exchange for s and p Gaussians on a
/// periodic `Frame.box`. Higher angular momenta are unsupported.
class KRHF : public cpu::Driver<ATV::scf::Phase>, public HF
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
    /// @brief Mesh charge [e]. Total electrons = nk ΣZ − charge.
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief |ΔA| convergence threshold [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Maximum SCF iterations.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Fermi width kBT [Hartree]. Zero selects integer filling.
    [[nodiscard]] double sigma_ha() const { return sigma_ha_; }

    /// @brief Construct k-point RHF.
    /// @param basis_in Gaussian basis (s and p functions).
    /// @param charge_in Cell charge [e].
    /// @param tol_in Energy change threshold [Hartree].
    /// @param max_iter_in Iteration cap.
    /// @param sigma_ha_in Nonnegative Fermi width [Hartree].
    explicit KRHF(BasisSet basis_in, int charge_in = 0, double tol_in = 1e-9, int max_iter_in = 40,
                  double sigma_ha_in = 0);

    /// @brief Release a live SCF workspace. Defined in the .cpp where the
    ///        stage loop is complete.
    ~KRHF() override;

    /// @brief Move. Stage pointers address a heap loop and stay valid.
    KRHF(KRHF&& /*other*/) noexcept;
    KRHF& operator=(KRHF&&) = delete;
    KRHF(const KRHF&) = delete;
    KRHF& operator=(const KRHF&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }

    /// @brief Analytic forces require integer filling.
    bool provides_force() const override { return sigma_ha_ == 0; }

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

    /// @brief Spin-summed occupations of the evaluated density.
    /// @return Unweighted electrons by k point and retained band.
    const std::vector<std::vector<double>>& occupations() const;

    /// @brief Chemical potential of the evaluated density.
    /// @return Hartree, absent for integer filling or a full spectrum.
    std::optional<double> chemical_potential() const;

    /// @brief Mean electron count.
    /// @return Electrons per cell.
    double electron_count() const;

    /// @brief Electronic entropy.
    /// @return Entropy per cell in units of kB.
    double entropy() const;

    /// @brief Helmholtz free energy E − kBT S.
    /// @return Hartree per cell, nuclear repulsion included.
    double free_energy() const { return energy_ha_ - sigma_ha_ * entropy(); }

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
    int charge_;
    double tol_;
    int max_iter_;
    double sigma_ha_;
    std::unique_ptr<Loop> loop_;
    double energy_ha_ = 0.0;
    int iterations_ = 0;
};

} // namespace ATV::cpu::scf
