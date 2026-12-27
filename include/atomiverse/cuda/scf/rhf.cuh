/// @file cuda/scf/rhf.cuh
/// @brief cuda::scf::RHF — concrete restricted Hartree–Fock (CUDA backend).
///
/// Mirror of `cpu::scf::RHF`: **constructor arguments** for parameters,
/// **Frame** as the only public I/O. The SCF iteration is
/// `cuda::Driver<scf::Phase>` (`fock → mix → diagonalize → density →
/// check`), the same stage order as `MeanFieldMethod`. PySCF
/// `scf.hf.kernel` is that loop (`get_fock` / `eig` / `make_rdm1` /
/// `energy_tot` / convergence). `energy_elec` is the electronic piece
/// (½ Tr((H+F)P)); `energy_tot` adds the nuclear repulsion.
/// `scf.diis.CDIIS.update` is the mix stage.
///
/// Not a Component. Outer `cuda::Evaluate` / `cuda::md::MD` nest it with
/// `set_evaluator` / `on(phase).add`, which mounts a private slot.
///
/// Uniform STO-3G s/p and ragged all-electron shells through g use
/// device integrals and analytic gradients. The const run omits forces.
///
/// Units: `kEnergy` [eV] from `run(Frame&)` only; forces `kAtom_f*`
/// [eV/Å]; `energy()` [Hartree]. `run(const Frame&)` writes nothing.
///
/// @code{.cpp}
///   cuda::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
///   rhf.run(frame);                 // overwrites kEnergy [eV]
///   const cpu::Frame& geometry = frame;
///   rhf.run(geometry);              // writes nothing; energy() [Ha]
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
#include "atomiverse/cpu/component/qm_engine.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/gradient_result.h"
#include "atomiverse/cuda/component/hf.cuh"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/cuda/observe/lowdin.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV {
namespace cuda {
namespace scf {

namespace internal {
class PolarResponse;
class MultipoleObserver;
} // namespace internal
struct RhfLoopState;
class MP2;
template <class Method>
class CCSD;
class SelectedCI;
class ADC;
namespace internal {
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
class RHF : public cuda::Driver<ATV::scf::Phase>,
            public cuda::DriverNode,
            public cuda::HF {
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Basis set (set at construction only).
    const cpu::scf::BasisSet basis;
    /// @brief Molecular charge [e] (electrons = ΣZ − charge).
    const int charge;
    /// @brief Density residual Frobenius tolerance [dimensionless].
    const double tol;
    /// @brief Maximum SCF iterations [dimensionless].
    const int max_iter;
    /// @brief Virtual-orbital level shift λ [Hartree] (0 = off).
    const double level_shift;

    /// @brief When true, nested Evaluate / the SCF epilogue may assemble
    ///        nuclear forces after SCF (standalone `forces()` always
    ///        computes them). Mutable for `with_gradient` chaining only.
    bool compute_force = true;

    /// @brief Request normalized Löwdin populations on standalone runs.
    /// @param enabled Enable analysis after convergence.
    /// @return This method.
    RHF& with_lowdin(bool enabled = true) &;

#ifndef ATV_GPU_HIP
    /// @brief Publish nuclear-centred moments in Frame units on mutable standalone runs.
    /// @param enabled Request origin, dipole and traceless quadrupole.
    /// @return This RHF method.
    RHF& with_multipoles(bool enabled = true) &;
#endif

    /// @brief Retain the latest successful standalone Löwdin analysis.
    /// @return Immutable snapshot, valid across reruns and method destruction.
    std::shared_ptr<const LowdinOutputs> result_handle() const;

    /// @brief External sites [Å, e] for standalone STO-3G s/p calculations.
    std::vector<cpu::EmbeddingSite> point_charges;
    /// @brief Include the Coulomb energy and forces between distinct sites.
    bool embed_self_energy = true;
    /// @brief Reaction forces from the last standalone force evaluation.
    /// @return Forces in input order [eV/Å], empty after energy-only runs.
    const std::vector<cpu::EmbeddingForce>& embedding_site_forces() const {
        return site_forces_;
    }

    /// @brief Construct RHF parameters (primary public form).
    /// @param basis_in Basis set (e.g. `BasisSet::STO3G`).
    /// @param charge_in Molecular charge [e].
    /// @param tol_in Residual tolerance [dimensionless].
    /// @param max_iter_in Max SCF iterations [dimensionless].
    /// @param level_shift_in Virtual level shift [Hartree].
    /// @param compute_force_in Nested force assembly default.
    explicit RHF(cpu::scf::BasisSet basis_in = cpu::scf::BasisSet::STO3G,
                 int charge_in = 0, double tol_in = 1e-9, int max_iter_in = 100,
                 double level_shift_in = 0.0, bool compute_force_in = true);

    /// @brief Destroy owned device SCF workspace (defined in .cu).
    ~RHF() override;
    /// @brief Move (const parameter fields are moved via construction).
    RHF(RHF&&) noexcept;
    RHF& operator=(RHF&&) = delete;
    RHF(const RHF&) = delete;
    RHF& operator=(const RHF&) = delete;

    /// @brief Enable / disable force assembly for nested Evaluate paths.
    RHF& with_gradient(bool enabled) & noexcept {
        compute_force = enabled;
        return *this;
    }
    /// @brief Enable / disable force assembly (rvalue chain).
    RHF&& with_gradient(bool enabled) && noexcept {
        compute_force = enabled;
        return std::move(*this);
    }

    /// @brief True when this method contributes a system energy.
    bool provides_energy() const override { return true; }
    /// @brief Force probe follows `compute_force` (`with_gradient`).
    bool provides_force() const override { return compute_force; }

    /// @brief Nested budget is the SCF iteration cap.
    /// @return `max_iter` [dimensionless].
    int default_budget() const override { return max_iter; }

    /// @brief Compile the stage Plan. Geometry-dependent integrals wait
    ///        until `run_nested_erased` (nuclei move between MD steps).
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief One full SCF (+ optional forces) on the parent's device frame.
    /// @param ctx Parent CUDA context (stream + loop slot, restored on exit).
    /// @param frame Parent device frame. Energy [eV] and forces [eV/Å].
    /// @param budget SCF iterations; `< 0` or `0` uses `max_iter`.
    /// @return Iterations executed.
    int run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                          int budget) override;

    /// @brief Drop a live device workspace, if `run_nested` was interrupted.
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

    /// @brief One-shot SCF on a host Frame (H2D → staged SCF → D2H).
    ///
    /// PySCF `scf.hf.kernel`. The total is `energy_elec` + nuclear
    /// repulsion (`energy_tot`). Overwrites `kEnergy` [eV]. Hartree
    /// stays on `energy()`.
    /// @param frame System state [Å, Z]; energy written back [eV on meta].
    void run(cpu::Frame& frame);

    /// @brief Same SCF as `run(Frame&)`, geometry read-only.
    ///
    /// `kernel` / `energy_elec` / `energy_tot` still run. Nuclear forces
    /// are not assembled, and the device frame is not retrieved, so
    /// positions, forces, and meta (including `kEnergy`) are unchanged.
    /// @param frame System state [Å, Z]. Not written.
    void run(const cpu::Frame& frame);

#ifndef ATV_GPU_HIP
    /// @brief Run energy-only RHF and solve static singlet CPHF.
    /// @param frame Geometry in run units. Receives the RHF energy.
    /// @return Symmetric 3 × 3 dipole polarizability in atomic units.
    xt::xtensor<double, 2> polarizability(cpu::Frame& frame);
#endif

    /// @brief Analytic nuclear forces after a device SCF.
    /// @param frame Geometry [Å, Z]; forces [eV/Å] and energy [eV] written.
    /// @return Forces [eV/Å] and energy [eV].
    cpu::scf::GradientResult forces(cpu::Frame& frame);

    /// @brief Total energy of the last successful standalone solve [Hartree].
    /// @throws std::logic_error Before standalone success, after failure, or
    /// after a nested solve; nested results reside on the parent's Frame.
    double energy() const {
        if (!energy_available_)
            throw std::logic_error(
                "cuda::scf::RHF::energy: no successful standalone result; "
                "nested energy is on the parent Frame");
        return energy_ha_;
    }

    /// @brief SCF iterations of the most recent solve.
    int iterations() const { return iterations_; }

    /// @brief True when the most recent force assembly used device kernels
    ///        for the gradient. False for energy-only. Out-of-coverage
    ///        `forces()` throws instead of a host fallback.
    bool last_force_on_device() const { return last_force_device_; }

    /// @brief True when the most recent SCF built integrals on device
    ///        (uniform or ragged), including a non-zero
    ///        level shift. False only if `run` / `forces` has not completed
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
    void run_(cpu::Frame& frame, const AfterSCF& after,
              Populations* populations = nullptr);
    friend class CCSD<RHF>;
    friend class internal::EspFit;
    friend class internal::MultipoleObserver;
    friend class SelectedCI;
    friend class ADC;
    void run_readonly_(const cpu::Frame& frame, internal::IpRequest* ip,
                       internal::EspFit* esp = nullptr);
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
    ///        loop. `run(Frame&)` and the nested mount pass
    ///        `compute_force`. `run(const Frame&)` passes false.
    /// @param host_current Nuclear Z was read at this call's host Frame boundary.
    /// @return Iterations executed.
    template <class Correlation = MP2>
    int drive_loop_(cuda::Context& ctx, cuda::Frame& frame, int budget,
                    bool nuclear_forces, bool host_current = false,
                    Correlation* correlation = nullptr, bool accumulate = false,
                    SelectedCI* selected = nullptr,
                    internal::IpRequest* ip = nullptr,
                    internal::EspFit* esp = nullptr, const AfterSCF& after = {},
                    internal::PolarResponse* response = nullptr,
                    Populations* populations = nullptr);

    /// @brief Walk this Driver's Plan once (one SCF iteration).
    void step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step);

    /// @brief Build or rebuild the private integral workspace at `frame`.
    void assemble_(cuda::Context& ctx, cuda::Frame& frame, bool host_current,
                   bool response_reference, internal::PolarResponse* response);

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

} // namespace scf
} // namespace cuda
} // namespace ATV
