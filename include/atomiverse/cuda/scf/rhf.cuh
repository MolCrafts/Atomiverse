/// @file cuda/scf/rhf.cuh
/// @brief cuda::scf::RHF — concrete restricted Hartree–Fock (CUDA backend).
///
/// Mirror of `cpu::scf::RHF`: **constructor arguments** for parameters,
/// **Frame** as the only public I/O. The SCF iteration is
/// `cuda::Driver<scf::Phase>` (`fock → mix → diagonalize → density → check`),
/// the same stage order as `MeanFieldMethod`. The electronic energy is ½
/// Tr((H+F)P); the total adds the nuclear repulsion. The mix stage is CDIIS.
///
/// Not a Component. Outer `cuda::Evaluate` / `cuda::md::MD` nest it with
/// `set_evaluator` / `on(phase).add`, which mounts a private slot.
///
/// Uniform STO-3G s/p and ragged all-electron shells through g use
/// device integrals and analytic gradients. The const run omits forces.
///
/// Units: `kEnergy` [eV] from `calc_energy(Frame&)` only; forces `kAtom_f*`
/// [eV/Å]; `energy()` [Hartree]. `calc_energy(const Frame&)` writes nothing.
///
/// @code{.cpp}
///   cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
///   rhf.calc_energy(frame);                 // overwrites kEnergy [eV]
///   const cpu::Frame& geometry = frame;
///   rhf.calc_energy(geometry);              // writes nothing; energy() [Ha]
///
///   cuda::md::MD sim;
///   sim.set_integrator(cuda::md::VelocityVerlet{0.5});
///   sim.set_evaluator(cuda::scf::RHF{cpu::scf::BasisSet::STO3G});
///   sim.build();
///   sim.run(frame, 3);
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
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/cuda/observe/lowdin.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include "atomiverse/electronic/energy_result.h"

namespace ATV::cuda::scf
{

namespace internal
{
class PolarResponse;
}
struct RhfLoopState;
class MP2;
template <class Method>
class CCSD;
class SelectedCI;
class ADC;
namespace internal
{
class EspFit;
struct IpRequest;
} // namespace internal
template <class Method>
class TDA;
template <class Method>
class DirectRPA;
template <class Method>
class TDHF;
template <class Method>
class FCI;

/// @brief Restricted Hartree–Fock on the CUDA backend.
///
/// Closed-shell RHF. Construct with basis (and optional SCF knobs); Frame
/// in/out only. The self-consistency loop is this Driver. Private device
/// scratch is released on return. Standalone results retain the device
/// orbitals, ERIs and shell data for response methods until the next solve or destruction.
class RHF : public cuda::Driver<ATV::scf::Phase>, public cuda::DriverNode, public cuda::HF
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set.
    [[nodiscard]] cpu::scf::BasisSet basis() const { return basis_; }
    /// @brief Molecular charge [e] (electrons = ΣZ − charge).
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Density residual Frobenius tolerance [dimensionless].
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Maximum SCF iterations [dimensionless].
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Virtual-orbital level shift λ [Hartree] (0 = off).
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

    /// @brief Embed a standalone STO-3G s/p calculation in point charges.
    /// @param sites Positions [Å] and charges [e], finite.
    /// @param self_energy Count the Coulomb energy and forces between distinct sites.
    void set_point_charges(std::vector<cpu::EmbeddingSite> sites, bool self_energy = true);
    /// @brief Embedding charges.
    [[nodiscard]] const std::vector<cpu::EmbeddingSite>& point_charges() const { return point_charges_; }
    /// @brief Whether the site–site Coulomb energy is counted.
    [[nodiscard]] bool embed_self_energy() const { return embed_self_energy_; }
    /// @brief Reaction forces from the last standalone force evaluation.
    /// @return Forces in input order [eV/Å], empty after energy-only runs.
    const std::vector<cpu::EmbeddingForce>& embedding_site_forces() const { return site_forces_; }

    /// @brief Construct RHF parameters (primary public form).
    /// @param basis_in Basis set (e.g. `BasisSet::STO3G`).
    /// @param charge_in Molecular charge [e].
    /// @param tol_in Residual tolerance [dimensionless].
    /// @param max_iter_in Max SCF iterations [dimensionless].
    /// @param level_shift_in Virtual level shift [Hartree].
    /// @param compute_force_in Nested force assembly default.
    explicit RHF(cpu::scf::BasisSet basis_in = cpu::scf::BasisSet::STO3G, int charge_in = 0, double tol_in = 1e-9,
                 int max_iter_in = 100, double level_shift_in = 0.0, bool compute_force_in = true);

    /// @brief Destroy owned device SCF workspace (defined in .cu).
    ~RHF() override;
    RHF(RHF&& /*other*/) noexcept;
    RHF& operator=(RHF&&) = delete;
    RHF(const RHF&) = delete;
    RHF& operator=(const RHF&) = delete;

    /// @brief True when this method contributes a system energy.
    bool provides_energy() const override { return true; }
    /// @brief Force probe follows `compute_force()`.
    bool provides_force() const override { return compute_force_; }

    /// @brief Nested budget is the SCF iteration cap.
    /// @return `max_iter()` [dimensionless].
    BigInt default_budget() const override { return max_iter_; }

    /// @brief Compile the stage Plan and allocate the workspace once.
    ///
    /// Each `run_nested_erased` then only refreshes the integrals.
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief One full SCF (+ optional forces) on the parent's device frame.
    /// @param ctx Parent CUDA context (stream + loop slot, restored on exit).
    /// @param frame Parent device frame. Energy [eV] and forces [eV/Å].
    /// @param budget SCF iterations; `< 0` or `0` uses `max_iter()`.
    /// @return Iterations executed.
    /// @throws std::runtime_error when the SCF does not converge.
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) override;

    /// @brief Drop a live device workspace, if `run_nested` was interrupted.
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief One-shot SCF on a host Frame (H2D → staged SCF → D2H).
    ///
    /// The total is the electronic energy plus the nuclear repulsion.
    /// Overwrites `kEnergy` [eV]. Hartree stays on `energy()`.
    /// @param frame System state [Å, Z]; energy written back [eV on meta].
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(cpu::Frame& frame);

    /// @brief Same SCF as `calc_energy(Frame&)`, geometry read-only.
    ///
    /// `kernel` / `energy_elec` / `energy_tot` still run. Nuclear forces
    /// are not assembled, and the device frame is not retrieved, so
    /// positions, forces, and meta (including `kEnergy`) are unchanged.
    /// @param frame System state [Å, Z]. Not written.
    /// @return Total energy [Hartree] and iterations of the converged SCF.
    ATV::electronic::EnergyResult calc_energy(const cpu::Frame& frame);

#ifndef ATV_GPU_HIP
    /// @brief Run energy-only RHF and solve static singlet CPHF.
    /// @param frame Geometry in run units. Receives the RHF energy.
    /// @return Symmetric 3 × 3 dipole polarizability in atomic units.
    xt::xtensor<double, 2> polarizability(cpu::Frame& frame);
#endif

    /// @brief Analytic nuclear forces after a device SCF.
    /// @param frame Geometry [Å, Z]; forces [eV/Å] and energy [eV] written.
    /// @return Forces [eV/Å] and energy [eV].
    cpu::scf::GradientResult calc_forces(cpu::Frame& frame);

    /// @brief Total energy of the last successful standalone solve [Hartree].
    /// @throws std::logic_error Before standalone success, after failure, or
    /// after a nested solve; nested results reside on the parent's Frame.
    double energy() const
    {
        if (!energy_available_)
        {
            throw std::logic_error("cuda::scf::RHF::energy: no successful standalone result; "
                                   "nested energy is on the parent Frame");
        }
        return energy_ha_;
    }

    /// @brief SCF iterations of the most recent solve.
    int iterations() const { return iterations_; }

    /// @brief Device workspace of a mounted method, for observers.
    ///
    /// The accepted density is in `P` after every nested solve.
    /// @throws std::logic_error unless the method is mounted on a driver.
    const SCFWorkspace& workspace() const;

    /// @brief True when the most recent force assembly used device kernels
    ///        for the gradient. False for energy-only. Out-of-coverage
    ///        `calc_forces()` throws instead of a host fallback.
    bool last_force_on_device() const { return last_force_device_; }

    /// @brief True when the most recent SCF built integrals on device
    ///        (uniform or ragged), including a non-zero
    ///        level shift. False only if `calc_energy` / `calc_forces` has not completed
    ///        a device SCF (a missing kernel throws instead of host-filling).
    bool last_scf_on_device() const { return last_device_sp_; }

  protected:
    /// @brief The method is the energy source; no extra component is required.
    void validate_components() const override {}

  private:
    template <class>
    friend class NPA;
    using Populations = std::vector<std::array<double, 2>>;
    friend class TkatchenkoScheffler;
    cpu::scf::GradientResult ts_reference_(cpu::Frame& frame);
    friend class MP2;
    friend class RTTDHF;
    using AfterSCF = std::function<void(const SCFWorkspace&)>;
    void run_(cpu::Frame& frame, const AfterSCF& after, Populations* populations = nullptr);
    friend class CCSD<RHF>;
    friend class internal::EspFit;
    friend class SelectedCI;
    friend class ADC;
    void run_readonly_(const cpu::Frame& frame, internal::IpRequest* ip, internal::EspFit* esp = nullptr);
    friend class TDA<RHF>;
    friend class DirectRPA<RHF>;
    friend class TDHF<RHF>;
    const SCFWorkspace& reference_() const;
    friend class FCI<RHF>;
    /// @brief Seed nuclear Z from a host Frame (path select before upload).
    void cache_host_types(const cpu::Frame& frame);

    /// @brief Bind fock/mix/diagonalize/density/check and the criterion.
    void wire_stages_();

    /// @brief SCF on an already-resident device frame.
    /// @param nuclear_forces Assemble device nuclear forces after the
    ///        loop. `calc_energy(Frame&)` and the nested mount pass
    ///        `compute_force()`. `calc_energy(const Frame&)` passes false.
    /// @param host_current Nuclear Z was read at this call's host Frame boundary.
    /// @return Iterations executed.
    template <class Correlation = MP2>
    int drive_loop_(cuda::Context& ctx, cuda::Frame& frame, int budget, bool nuclear_forces, bool host_current = false,
                    Correlation* correlation = nullptr, bool accumulate = false, SelectedCI* selected = nullptr,
                    internal::IpRequest* ip = nullptr, internal::EspFit* esp = nullptr, const AfterSCF& after = {},
                    internal::PolarResponse* response = nullptr, Populations* populations = nullptr);

    /// @brief Walk this Driver's Plan once (one SCF iteration).
    void step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step);

    /// @brief Allocate the private workspace for the nuclei in `host_Z_`.
    void assemble_(cuda::Context& ctx, cuda::Frame& frame, bool response_reference, internal::PolarResponse* response);

    /// @brief Setup of a nested method: read Z, then `assemble_`.
    void mount_(cuda::Context& ctx, cuda::Frame& frame);

    /// @brief Sync, destroy components, shut the backend down. Does not
    ///        retrieve: `to_cpu` would overwrite host positions, forces,
    ///        and `kEnergy`.
    void release_backend_();

    /// @brief Free the private integral workspace, if any.
    void release_engine_();

    /// @brief Device analytic forces into `frame` [eV/Å].
    void assemble_forces_(cuda::Context& ctx, cuda::Frame& frame);

    /// @brief One D2H of the device energy scalar into `energy_ha_` [Ha].
    void pull_energy_(cuda::Context& ctx, cuda::Frame& frame);

    cpu::scf::BasisSet basis_;
    int charge_;
    double tol_;
    int max_iter_;
    double level_shift_;
    bool compute_force_;
    std::vector<cpu::EmbeddingSite> point_charges_;
    bool embed_self_energy_ = true;
    std::unique_ptr<RhfLoopState> loop_;
    double energy_ha_ = 0.0;
    bool energy_available_ = false;
    int iterations_ = 0;
    bool last_force_device_ = false;
    bool last_device_sp_ = false;
    /// Nuclear Z [e] for shell packing; refreshed only at an identity change.
    std::vector<int> host_Z_;
    std::vector<cpu::EmbeddingForce> site_forces_;
};

} // namespace ATV::cuda::scf
