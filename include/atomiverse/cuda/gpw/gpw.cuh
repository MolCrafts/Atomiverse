/// @file cuda/gpw/gpw.cuh
/// @brief `cuda::gpw::GpwDft` — concrete GPW DFT method on CUDA (product).
///
/// Public twin of `cpu::gpw::GpwDft` for periodic Γ and multi-k DIIS with
/// fixed occupations, Padé or PBE-family XC (PBE, PBEsol, RevPBE, RPBE), and
/// Monkhorst–Pack or explicit k points. RKS supports single-grid and
/// REL_CUTOFF multigrid, and collinear UKS supports single-grid. Stages under
/// `cuda/gpw/internal/` are composed inside `calc_energy()` and are never the user API.
///
/// The SCF iterates on the device in every supported case. The host computes:
///   * geometry setup, once per geometry: Γ S, T and nonlocal matrices, basis
///     grids or product lists, Bloch phases, ionic fields, and the AO
///     derivative integrals of the Γ RKS force;
///   * the start vectors of a multi-k SCF;
///   * the forces of collinear UKS and of multi-k sampling, from the retrieved
///     density and potentials (`cpu::gpw::internal::gpw_forces_from_scf`);
///   * the stress of every case, by strain differences at fixed density.
/// Γ RKS forces run on the device, on a single grid and on a multigrid.
///
/// With device criteria a conditional graph gates KS builds. Device
/// predicates guard orbital commits and history updates. The driver
/// keeps at most two four-iteration chunks in flight. The first terminal
/// iteration fixes the result and the reported iteration count.
/// SCF setup rejects additional phase components and criteria without a
/// device_policy(). Energy and residual tolerances are in Ha.
///
/// Unsupported parameters throw with a how-to (no silent CPU-SCF fallback).
///
/// @code
///   cuda::gpw::GpwDft m({{el, basis, pot}}, /*cutoff_ry=*/100.0,
///                       cpu::xc::XCType::PADE);
///   // m.set_spin(7, 5);           // UKS; without it a closed shell
///   m.build(frame);                // cell from frame.box, Z → kinds
///   const auto& res = m.calc_energy(frame); // kEnergy [eV]; result in Hartree
///   m.calc_forces(frame);          // kAtom_f* [eV/Å]
///   auto sigma = m.calc_stress(frame);  // eV/Å³; kStress = sigma * volume [eV]
/// @endcode
#pragma once

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <memory>

#include <array>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace ATV
{
namespace gaussian_core
{
class Model;
}

namespace cuda::gpw
{

/// @brief Result type shared verbatim with the CPU method (energy in Hartree).
using ::ATV::cpu::gpw::GpwResult;
struct GpwLoopState;
namespace internal
{
struct GpwDftAccess;
class GpwForceWorkspace;
} // namespace internal

/// @brief Concrete GPW DFT method on CUDA — the parameters of
///        `cpu::gpw::GpwParameters` + `build` / `calc_energy` / `last_result`.
///
/// Periodic Γ and multi-k DIIS with fixed occupations. A closed shell runs on
/// one density grid or several, collinear UKS on one. The dispersion term is
/// D2 on a periodic orthorhombic cell, for standalone solves only: its image
/// sum is evaluated once per solve on the solver stream, its stress has
/// diagonal entries only, and bin and image tile counts must each fit a signed
/// 32-bit index. `build` and every solve refuse a parameter without a device path.
/// Move-only.
class GpwDft : public cuda::Driver<ATV::gpw::Phase>, public cuda::DriverNode, public cpu::gpw::GpwParameters
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief GPW method with four grid levels at 280 Ry by default.
    /// @param kinds One basis and GTH potential per element.
    /// @param xc Exchange–correlation functional.
    GpwDft(std::vector<cpu::gpw::Kind> kinds, cpu::xc::XCType xc);

    /// @brief GPW Kohn–Sham method (same signature as `cpu::gpw::GpwDft`).
    /// @param kinds One basis + GTH entry per element in the Frames to solve.
    /// @param cutoff_ry Density grid cutoff [Ry].
    /// @param xc PADE or PBE/PBEsol/RevPBE/RPBE for either spin mode.
    /// @param subgrid_cutoffs_ry Optional descending list of coarser cutoffs [Ry].
    GpwDft(std::vector<cpu::gpw::Kind> kinds, double cutoff_ry, cpu::xc::XCType xc,
           std::vector<double> subgrid_cutoffs_ry = {});
    ~GpwDft() override;
    GpwDft(const GpwDft&) = delete;
    GpwDft& operator=(const GpwDft&) = delete;
    /// Move an unattached method; a live Runtime binding rejects moves.
    GpwDft(GpwDft&& /*other*/) noexcept;
    GpwDft& operator=(GpwDft&&) = delete;

    /// @brief Validate against a Frame and copy its orthorhombic cell.
    ///
    /// Reads the cell from `frame.box` [Å → Bohr]. Each atom's Z must match one
    /// kind. A closed shell takes its occupation from the valence electron
    /// count.
    /// @param reference Geometry [Å] + Z.
    /// @throws std::invalid_argument on an empty Frame, a sheared cell, a Z
    ///         with no `Kind`, an odd valence count without `set_spin`, or a
    ///         parameter without a device path.
    void build(const cpu::Frame& reference);

    /// @brief DIIS SCF at the Frame geometry. Does not write the Frame.
    /// @param frame Geometry [Å] + Z. The cell is read from `frame.box`.
    /// @param guess_C Optional Γ MO warm-start.
    /// @param guess_P Optional Γ density warm-start.
    /// @param guess_P_beta Optional UKS β density.
    /// @return Owned result (Hartree), valid until the next `calc_energy()`.
    /// @throws std::logic_error when called before `build()`.
    GpwResult& calc_energy(const cpu::Frame& frame, const cpu::linalg::RealMatrix* guess_C = nullptr,
                           const cpu::linalg::RealMatrix* guess_P = nullptr,
                           const cpu::linalg::RealMatrix* guess_P_beta = nullptr);

    /// @brief `calc_energy(const Frame&)`, then write `kEnergy` [eV].
    /// @param frame Geometry in, energy meta out.
    /// @return Owned result (Hartree).
    GpwResult& calc_energy(cpu::Frame& frame, const cpu::linalg::RealMatrix* guess_C = nullptr,
                           const cpu::linalg::RealMatrix* guess_P = nullptr,
                           const cpu::linalg::RealMatrix* guess_P_beta = nullptr);

    /// @brief SCF plus analytic forces into `kAtom_f*` [eV/Å] and `kEnergy` [eV].
    ///        Γ RKS forces are contracted on the device; collinear UKS and
    ///        multi-k forces are assembled on the CPU after the SCF.
    /// @param frame Geometry in, forces and energy out.
    /// @return The SCF result that produced the forces.
    /// @throws std::runtime_error if the SCF does not converge.
    GpwResult& calc_forces(cpu::Frame& frame);

    /// @brief One device SCF followed by host fixed-P cell-stress assembly.
    ///
    /// Uses the converged result of this call without a second SCF. Central
    /// differences (`set_stress_strain`, `set_stress_axes`) rebuild the host
    /// operators at fixed fractional coordinates and density matrix. This is
    /// a hybrid assembly, not a device-only or closed-form stress tensor.
    /// Only orthorhombic diagonal strains are implemented; shear is zero.
    /// Overwrites `kEnergy` [eV] and the extensive virial `kStress = sigma *
    /// volume` [eV], preserving the Frame's forces. Sign convention:
    /// sigma = -(1/volume) dE/dstrain, matching the CPU GPW method.
    /// @param frame Positions [Å], species Z, orthorhombic cell [Å].
    /// @return Intensive stress [eV/Å³], Voigt xx,yy,zz,xy,xz,yz.
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::invalid_argument for unsupported settings or invalid strain.
    /// @throws std::runtime_error if the SCF does not converge.
    std::array<double, 6> calc_stress(cpu::Frame& frame);

    /// @brief Result of the most recent `calc_energy()` (`converged==false` before first).
    const GpwResult& last_result() const { return result_; }

    /// Electronic source mounted directly on an outer CUDA Driver.
    bool provides_energy() const { return true; }
    bool provides_force() const { return true; }
    bool provides_system_stress() const { return true; }
    BigInt default_budget() const override { return max_iter(); }
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;
    /// @brief Evaluate on the parent's stream, accumulating requested outputs.
    /// @throws std::runtime_error if the SCF does not converge in `budget`.
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) override;
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

  protected:
    void validate_components() const override {}

  private:
    bool uses_resident_forces() const { return !is_uks() && !uses_kpath(); }

    friend struct internal::GpwDftAccess;
    using GpwAtom = cpu::gpw::internal::GpwAtom;
    using GpwGeometry = cpu::gpw::internal::GpwGeometry;
    using GpwWorkspace = cpu::gpw::internal::GpwWorkspace;
    /// @brief `levels` density grids before `set_grid` (empty: from the subgrid cutoffs).
    GpwDft(std::vector<cpu::gpw::Kind> kinds, double cutoff_ry, cpu::xc::XCType xc,
           std::vector<double> subgrid_cutoffs_ry, std::optional<int> levels);
    void validate_slice_() const;
    const ATV::pw::D2* d2_() const { return std::get_if<ATV::pw::D2>(&dispersion()); }
    std::vector<GpwAtom> prepare_(const cpu::Frame& frame);
    GpwGeometry assemble_geometry_(std::vector<GpwAtom> atoms) const;
    struct ScfAssembly;
    struct DeviceState;
    void release_backend_();
    void drive_stages_(cuda::Context& ctx, cuda::Frame& frame, int budget);
    GpwResult& solve_(const ScfAssembly& assembly, GpwWorkspace& workspace, const cpu::linalg::RealMatrix* guess_C,
                      const cpu::linalg::RealMatrix* guess_P, const cpu::linalg::RealMatrix* guess_P_beta,
                      cuda::Context& ctx, cuda::Frame& frame, int budget,
                      std::vector<std::array<double, 3>>* resident_force = nullptr,
                      cuda::Frame* resident_target = nullptr, std::array<double, 6>* resident_stress = nullptr);
    GpwResult& solve_kpoints_(const GpwGeometry& geometry, GpwWorkspace& workspace, cuda::Context& ctx,
                              cuda::Frame& frame, int budget);
    GpwResult& standalone_(const cpu::Frame& geometry, const cpu::linalg::RealMatrix* guess_C,
                           const cpu::linalg::RealMatrix* guess_P, const cpu::linalg::RealMatrix* guess_P_beta,
                           std::vector<std::array<double, 3>>* force, std::array<double, 6>* stress);
    void build_force_workspace_(const GpwGeometry& geometry, const gaussian_core::Model& core_overlap,
                                cudaStream_t stream, internal::GpwForceWorkspace& workspace) const;
    /// @brief The same parameters for the CPU force and stress assemblies.
    cpu::gpw::GpwDft cpu_shell_() const;
    std::vector<std::array<double, 3>> forces_from_state_(const GpwGeometry& geometry, const GpwResult& scf,
                                                          const GpwWorkspace& workspace, cudaStream_t stream,
                                                          cuda::Frame* accumulate_into = nullptr);
    std::array<double, 6> stress_from_state_(const GpwGeometry& geometry, const GpwResult& scf,
                                             const GpwWorkspace& workspace) const;

    double cell_[3] = {0, 0, 0}; // Private per-call geometry, from Frame only.
    GpwResult result_{};
    bool built_ = false;
    std::unique_ptr<GpwLoopState> loop_;
    std::unique_ptr<DeviceState> device_; ///< Freed with the owning stream.
};

} // namespace cuda::gpw

} // namespace ATV
