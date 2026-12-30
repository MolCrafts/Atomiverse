/// @file cuda/scf/kuhf.cuh
/// @brief Standalone unrestricted periodic HF with resident FP64 iterations.
#pragma once

#include <memory>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/electronic/energy_result.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cuda::scf
{

struct KuhfLoop;

/// @brief Device KUHF (FFTDF J/K, Ewald exchange divergence).
/// Graph replay requires the built-in stages and energy criterion.
/// calc_energy() rejects additional components and termination policies.
class KUHF : public cuda::Driver<ATV::scf::Phase>, public cuda::HF
{
  public:
    /// @brief Use electronic native units.
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set.
    [[nodiscard]] cpu::scf::BasisSet basis() const { return basis_; }
    /// @brief k points of the solve. Default Γ alone.
    /// @param mesh Uniform mesh. The exchange couples every pair of its points,
    ///        so `time_reversal` must be false. An even axis avoids Γ unless
    ///        the mesh is centered on it. A list of points is not accepted:
    ///        the Ewald correction of the exchange needs a uniform mesh.
    /// @throws std::invalid_argument when `time_reversal` is set or an axis
    ///         has less than one point.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief The sampled k mesh.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return k_points_; }
    /// @brief Alpha population across the entire mesh [electrons].
    [[nodiscard]] int n_alpha() const { return n_alpha_; }
    /// @brief Beta population across the entire mesh [electrons].
    [[nodiscard]] int n_beta() const { return n_beta_; }
    /// @brief Cell charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief |ΔE| threshold [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Construct device k-point UHF.
    /// @param basis_in Gaussian basis (s functions on this path).
    /// @param alpha Alpha population [electrons].
    /// @param beta Beta population [electrons].
    /// @param charge_in Cell charge [e].
    /// @param tol_in Energy change [Hartree].
    /// @param max_iter_in Iteration cap.
    KUHF(cpu::scf::BasisSet basis_in, int alpha, int beta, int charge_in = 0, double tol_in = 1e-9,
         int max_iter_in = 40);

    /// @brief Release a live device workspace. Defined in the .cu.
    ~KUHF() override;
    /// @brief Move. Stage pointers address a heap loop and stay valid.
    KUHF(KUHF&&) noexcept;
    KUHF& operator=(KUHF&&) = delete;
    KUHF(const KUHF&) = delete;
    KUHF& operator=(const KUHF&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }
    /// @brief No analytic nuclear gradient on this path.
    bool provides_force() const override { return false; }

    /// @brief SCF. Overwrites `kEnergy` and `kEnergyElectronic` [eV].
    /// @param frame Orthorhombic cell, positions [Å].
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(cpu::Frame& frame);

    /// @brief SCF without writing the Frame.
    /// @param frame Orthorhombic cell (read only).
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(const cpu::Frame& frame);

    /// @brief Throws `kuhf_nuclear_forces`.
    /// @param frame Unused.
    /// @return Never returns.
    cpu::scf::GradientResult calc_forces(cpu::Frame& frame);

    /// @brief Last total energy [Hartree].
    /// @return Total energy [Hartree], nuclear repulsion included.
    double energy() const { return energy_ha_; }
    /// @brief Electronic contribution to the last accepted energy.
    /// @return Energy [Hartree] excluding nuclear repulsion.
    double electronic_energy() const { return electronic_ha_; }
    /// @brief Occupations in spin, k, then ascending valid band order.
    /// @return Unit occupations [electrons] for the accepted density.
    const std::vector<int>& occupations() const { return occupations_; }
    /// @brief Iterations of the last converged `calc_energy`.
    /// @return Iteration count [dimensionless].
    int iterations() const { return iterations_; }

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    void solve(cpu::Frame& frame);
    void release_backend_();

    cpu::scf::BasisSet basis_;
    ATV::electronic::MonkhorstPack k_points_{{1, 1, 1}, /*gamma_centered=*/false, /*time_reversal=*/false};
    int n_alpha_;
    int n_beta_;
    int charge_;
    double tol_;
    int max_iter_;
    std::unique_ptr<KuhfLoop> loop_;
    std::vector<int> occupations_;
    double electronic_ha_ = 0;
    double energy_ha_ = 0.0;
    int iterations_ = 0;
};

} // namespace ATV::cuda::scf
