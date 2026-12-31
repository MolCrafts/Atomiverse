/// @file cuda/scf/uhf.cuh
/// @brief cuda::scf::UHF — unrestricted Hartree–Fock on the CUDA backend.
///
/// Mirror of `cpu::scf::UHF` for the device envelope: constructor arguments,
/// Frame in/out, SCF as `cuda::Driver<scf::Phase>`
/// (`fock → mix → diagonalize → density → check`).
///
/// **Device only.** STO-3G with every shell l ≤ 1 builds S, T, V, ERI, both
/// Fock matrices, both densities, CDIIS, and the analytic gradient on device.
/// Anything else throws and names the missing kernel (`launch_eri_sp` /
/// `launch_uhf_forces_sp`). There is no host-ERI fill.
///
/// The device loop starts from the spin-averaged MINAO density. Overlap
/// projection of that guess uses device overlap integrals and a device Cholesky
/// solve. Only geometry-independent element constants are uploaded at setup. An
/// element without a MINAO table keeps the core-Hamiltonian start.
///
/// ΔSCF uses a promoted alpha determinant and independent spin selectors.
///
/// Units: `kEnergy` [eV]; forces `kAtom_f*` [eV/Å]; `energy()` [Hartree].
///
/// @code{.cpp}
///   cuda::scf::UHF uhf{cpu::scf::BasisSet::STO3G, /*n_alpha=*/1,
///                      /*n_beta=*/0, /*charge=*/1};
///   uhf.calc_energy(frame);
///   uhf.calc_forces(frame);
/// @endcode
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/delta_scf.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cpu/scf/scf_enums.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/cuda/observe/lowdin.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cpu::scf
{
struct SCFInitialGuess;
}

namespace ATV::cuda::scf
{

struct UhfLoopState;
template <class Method>
class CCSD;
namespace internal
{
class PostHF;
class UhfScfCycle;
} // namespace internal
template <class Method>
class TDA;
class MP2;

/// @brief Unrestricted Hartree–Fock on the CUDA backend.
class UHF : public cuda::Driver<ATV::scf::Phase>, public cuda::DriverNode, public cuda::HF
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set.
    [[nodiscard]] cpu::scf::BasisSet basis() const { return basis_; }
    /// @brief Alpha electrons (occupation 1 on the lowest α eigenvectors).
    [[nodiscard]] int n_alpha() const { return n_alpha_; }
    /// @brief Beta electrons (occupation 1 on the lowest β eigenvectors).
    [[nodiscard]] int n_beta() const { return n_beta_; }
    /// @brief Molecular charge [e]. `n_alpha + n_beta` must equal ΣZ − charge.
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Density residual Frobenius tolerance [dimensionless].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Maximum SCF iterations [dimensionless].
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Virtual-orbital level shift λ [Hartree], both spins (0 = off).
    [[nodiscard]] double level_shift() const { return level_shift_; }

    /// @brief Assemble nuclear forces when a loop calls the method (default true).
    ///        `calc_forces()` always computes them.
    void set_compute_force(bool enabled) { compute_force_ = enabled; }
    /// @brief Whether a loop gets forces.
    [[nodiscard]] bool compute_force() const { return compute_force_; }

    /// @brief Request normalized Löwdin populations on standalone runs.
    /// @param enabled Enable analysis after convergence.
    void set_lowdin(bool enabled = true);

    /// @brief Retain the latest successful standalone Löwdin analysis.
    /// @return Immutable snapshot, valid across reruns and method destruction.
    std::shared_ptr<const LowdinOutputs> result_handle() const;

    /// @brief Construct UHF parameters.
    /// @param basis_in Basis set. Device path accepts STO-3G only.
    /// @param n_alpha_in Alpha electrons.
    /// @param n_beta_in Beta electrons.
    /// @param charge_in Molecular charge [e].
    /// @param tol_in Residual tolerance [dimensionless].
    /// @param max_iter_in Max SCF iterations.
    /// @param level_shift_in Virtual shift [Hartree], applied per spin.
    /// @param compute_force_in Nested force assembly default.
    explicit UHF(cpu::scf::BasisSet basis_in, int n_alpha_in, int n_beta_in, int charge_in = 0, double tol_in = 1e-9,
                 int max_iter_in = 100, double level_shift_in = 0.0, bool compute_force_in = true);

    ~UHF() override;
    /// @brief Release the standalone reference and its stream.
    void shutdown() override;
    UHF(UHF&& /*other*/) noexcept;
    UHF& operator=(UHF&&) = delete;
    UHF(const UHF&) = delete;
    UHF& operator=(const UHF&) = delete;

    bool provides_energy() const override { return true; }
    bool provides_force() const override { return compute_force_; }
    BigInt default_budget() const override { return max_iter_; }

    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) override;
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief One-shot SCF. Writes `kEnergy` [eV].
    /// @param frame Geometry [Å, Z].
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(cpu::Frame& frame);
    /// @brief Same SCF without writing the Frame.
    /// @param frame Geometry [Å, Z].
    /// @return As above.
    ATV::electronic::EnergyResult calc_energy(const cpu::Frame& frame);

    /// @brief Promote an alpha electron and solve both UHF states.
    /// @param frame Geometry [Å, Z]. Receives the excited energy in run units.
    /// @param from Occupied alpha MO index (zero based).
    /// @param to Virtual alpha MO index (zero based).
    /// @param style Frozen (IMOM) or updated (MOM) reference.
    /// @return Ground and excited totals [Ha], vertical gap [eV] and convergence.
    cpu::scf::DeltaScfResult delta_scf(cpu::Frame& frame, int from, int to,
                                       cpu::scf::MomStyle style = cpu::scf::MomStyle::IMOM);

    /// @brief Read the last successful ΔSCF solution.
    /// @return Excited determinant with occupations in original MO order.
    const cpu::scf::SlaterDeterminant& determinant() const;

    /// @brief SCF plus analytic nuclear forces.
    /// @param frame Geometry [Å, Z]. Forces [eV/Å] and energy [eV] written.
    /// @return Forces [eV/Å] and energy [eV].
    cpu::scf::GradientResult calc_forces(cpu::Frame& frame);

    /// @brief Total energy of the last successful standalone solve [Hartree].
    /// @throws std::logic_error Before standalone success, after failure, or
    /// after a nested solve; nested results reside on the parent's Frame.
    double energy() const
    {
        if (!energy_available_)
        {
            throw std::logic_error("cuda::scf::UHF::energy: no successful standalone result; "
                                   "nested energy is on the parent Frame");
        }
        return energy_ha_;
    }
    /// @brief SCF iterations of the most recent solve.
    int iterations() const { return iterations_; }
    /// @brief True when the last force assembly used `launch_uhf_forces_sp`.
    bool last_force_on_device() const { return last_force_device_; }
    /// @brief True when the last SCF used device s/p integrals.
    bool last_scf_on_device() const { return last_device_sp_; }

  protected:
    void validate_components() const override {}

  private:
    template <class>
    friend class NPA;
    using Populations = std::vector<std::array<double, 2>>;
    void run_(cpu::Frame& frame, Populations* populations);
    friend class CCSD<UHF>;
    /// @brief A method that alternates its own iterations with those of the SCF.
    using Solve = std::function<void(cuda::Context&, cuda::Frame&, internal::UhfScfCycle&)>;
    void ground_state_(cpu::Frame& frame, Solve solve);
    friend class TDA<UHF>;
    const internal::UhfScfCycle& reference_(void*& stream) const;
    friend class MP2;
    void solve_(cpu::Frame& frame, internal::PostHF* post, const cpu::scf::SCFInitialGuess* guess,
                Populations* populations = nullptr);
    void cache_host_types(const cpu::Frame& frame);
    void wire_stages_();
    int drive_loop_(cuda::Context& ctx, cuda::Frame& frame, int budget, bool host_current = false,
                    internal::PostHF* post = nullptr, const cpu::scf::SCFInitialGuess* guess = nullptr,
                    Populations* populations = nullptr);
    void step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step);
    /// @brief Allocate the private workspace for the nuclei in `host_Z_`.
    void assemble_(cuda::Context& ctx, cuda::Frame& frame);
    /// @brief Setup of a nested method: read Z, then `assemble_`.
    void mount_(cuda::Context& ctx, cuda::Frame& frame);
    void release_engine_();
    void release_reference_();
    void assemble_forces_(cuda::Context& ctx, cuda::Frame& frame);
    void pull_energy_(cuda::Context& ctx, cuda::Frame& frame);

    cpu::scf::BasisSet basis_;
    int n_alpha_;
    int n_beta_;
    int charge_;
    double tol_;
    int max_iter_;
    double level_shift_;
    bool compute_force_;
    std::unique_ptr<UhfLoopState> loop_;
    double energy_ha_ = 0.0;
    bool energy_available_ = false;
    int iterations_ = 0;
    bool last_force_device_ = false;
    bool last_device_sp_ = false;
    std::vector<int> host_Z_;
};

} // namespace ATV::cuda::scf
