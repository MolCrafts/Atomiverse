/// @file cuda/scf/krhf.cuh
/// @brief cuda::scf::KRHF — k-point restricted Hartree–Fock on device.
///
/// Same preset shape as `cpu::scf::KRHF`: `cuda::Driver<scf::Phase>`
/// (`fock → mix → diagonalize → density → check`) plus the `cuda::HF` tag.
/// Setup packs geometry, the s-basis, the FFT mesh and the core Hamiltonian.
/// The SCF step (Coulomb, exchange, Fock, diagonalization, occupation, density)
/// runs on device. l > 0 throws `krhf_ao_lgt0`. Forces throw
/// `krhf_nuclear_forces`.
#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/electronic/energy_result.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cuda::scf
{

struct KrhfLoop;

/// @brief Device KRHF (FFTDF J/K, Ewald exchange divergence).
class KRHF : public cuda::Driver<ATV::scf::Phase>, public cuda::DriverNode, public cuda::HF
{
  public:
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
    /// @brief Cell charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief |ΔE| or |ΔA| threshold [Hartree].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Thermal width kBT [Ha]. Zero selects integer filling.
    [[nodiscard]] double sigma_ha() const { return sigma_ha_; }

    /// @brief Construct device k-point RHF.
    /// @param basis_in Gaussian basis (s functions on this path).
    /// @param charge_in Cell charge [e].
    /// @param tol_in Energy change [Hartree].
    /// @param max_iter_in Iteration cap.
    /// @param sigma_ha_in Thermal width [Ha], finite and nonnegative.
    explicit KRHF(cpu::scf::BasisSet basis_in, int charge_in = 0, double tol_in = 1e-9, int max_iter_in = 40,
                  double sigma_ha_in = 0);

    /// @brief Release a live device workspace. Defined in the .cu.
    ~KRHF() override;
    /// @brief Move. Stage pointers address a heap loop and stay valid.
    KRHF(KRHF&& /*other*/) noexcept;
    KRHF& operator=(KRHF&&) = delete;
    KRHF(const KRHF&) = delete;
    KRHF& operator=(const KRHF&) = delete;

    /// @brief This product contributes a total energy.
    bool provides_energy() const override { return true; }
    /// @brief No analytic nuclear gradient on this path.
    bool provides_force() const override { return false; }

    /// @brief Nested budget is the SCF iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter_; }

    /// @brief Compile the stage Plan. Device buffers wait until the solve.
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief Integer filling only. One SCF on the parent's device frame. Accumulates the energy
    ///        scalar [eV].
    ///
    /// Reads the positions and the cell of the parent frame back to the host,
    /// once per call. They cannot stay on the device: the host sizes the device
    /// arrays of the solve from them (the lattice images of the AO pairs from
    /// the spread of the atoms, the bands kept at each k point from the
    /// overlap eigenvalues) and sums the Ewald energy of the nuclei. A solve
    /// costs many times this copy of 3N+9 numbers, and the method has no
    /// forces, so it only adds an energy to a parent step.
    /// @param ctx Parent context (stream + loop slot, restored on exit).
    /// @param frame Parent device frame.
    /// @param budget SCF iterations; `<= 0` uses `max_iter()`.
    /// @return Iterations executed.
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) override;

    /// @brief Drop a device workspace left open by an interrupted nest.
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief SCF. Overwrites `kEnergy` and `kEnergyElectronic` [eV].
    /// @param frame Orthorhombic cell, positions [Å].
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(cpu::Frame& frame);

    /// @brief SCF without writing the Frame.
    /// @param frame Orthorhombic cell (read only).
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(const cpu::Frame& frame);

    /// @brief Throws `krhf_nuclear_forces`.
    /// @param frame Unused.
    /// @return Never returns.
    cpu::scf::GradientResult calc_forces(cpu::Frame& frame);

    /// @brief Last total energy [Hartree].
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

    /// @brief Iterations of the last converged `calc_energy`.
    /// @return Iteration count [dimensionless].
    int iterations() const { return iterations_; }

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    enum class Write
    {
        None,
        Overwrite,
        Accumulate
    };

    /// @brief SCF on `host` geometry, kernels on `ctx.stream`.
    /// @param ctx Stream and loop slot.
    /// @param host Geometry the assembler reads.
    /// @param device Parent device frame when accumulating; null standalone.
    /// @param budget Iteration cap; `<= 0` uses `max_iter()`.
    /// @param write Host overwrite, device accumulate, or no Frame write.
    /// @return Iterations executed.
    int drive(cuda::Context& ctx, cpu::Frame& host, cuda::Frame* device, int budget, Write write);

    /// @brief Walk this Driver's Plan once (one SCF iteration).
    void step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step);

    /// @brief Sync, destroy components, shut the backend down. Does not
    ///        retrieve: `to_cpu` would overwrite host meta from the device
    ///        scalar, which this SCF does not publish.
    void release_backend_();

    cpu::scf::BasisSet basis_;
    ATV::electronic::MonkhorstPack k_points_{{1, 1, 1}, /*gamma_centered=*/false, /*time_reversal=*/false};
    int charge_;
    double tol_;
    int max_iter_;
    double sigma_ha_;
    std::unique_ptr<KrhfLoop> loop_;
    double energy_ha_ = 0.0;
    int iterations_ = 0;
};

} // namespace ATV::cuda::scf
