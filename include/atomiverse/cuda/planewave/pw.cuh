/// @file cuda/planewave/pw.cuh
/// @brief cuda::pw::PW — concrete plane-wave DFT method (CUDA).
///
/// The CUDA twin of `cpu::pw::PW` with the same parameters
/// (`cpu::pw::PWParameters`): `Frame` is the only I/O currency, and the self-consistency loop is owned by
/// this method object as `cuda::Driver<pw::Phase>`. Standalone and nested
/// calls share the same staged SCF and its accepted device density.
///
/// The device path is a strict subset of the CPU path. Settings the GPU
/// cannot honour make `calc_energy()` throw with a how-to — the class never
/// silently degrades to a different Hamiltonian. Supported today:
/// restricted (nspin = 1) with fixed closed-shell occupations **or**
/// metallic smearing (Fermi–Dirac / Gaussian / Methfessel–Paxton) and
/// `XCType::LSDA` or PZ81 (resident Gamma Fermi-Dirac or fixed spin) or the PBE family (`PBE`, `PBEsol`, `RevPBE`, `RPBE`, `PW86PBE`);
/// collinear UKS (`spin_polarized`, integer multiplicity) with the same XC set,
/// fixed occupation **or** metallic smear with shared μ. Methfessel–Paxton
/// corrections admit signed quasi-occupations outside the probability range.
/// Restricted smear forces and restricted smear cell stress are on
/// device; collinear LSDA/PBE-family spin forces (fixed-occ **and** smear)
/// and spin cell stress (fixed-occ or fractional occupations) are
/// supported. Gamma RKS/UKS fixed/FD LSDA/PBE-family uses one certified final-band ensemble
/// for closed-form force/stress assembly and one nested device publication.
/// Cold radial/Ewald setup remains host work. Other cell-stress paths use
/// frozen-density NSCF strain differences, with both strained spin spectra
/// refilled at one shared chemical potential.
///
/// k-points are NOT distributed across MPI ranks on this backend: every
/// rank computes every k-point of the Monkhorst-Pack set, so `n_kpts_local`
/// always equals `n_kpts`. Run one rank per calculation, or use
/// `cpu::pw::PW` under an MPI launcher.
///
/// @code
///   cuda::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("Si_lda_nc.upf")},
///                   /*ecut_ry=*/15.0, /*k_mesh=*/2, cpu::xc::XCType::LSDA};
///   pw.build(frame);
///   const auto& result = pw.calc_energy(frame);   // energy [Ry] / energy_ha [Ha]
/// @endcode
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/internal/solve_key.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/planewave/pw_parameters.h"
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ATV::cpu::pw::internal
{
struct PWSetup;
struct PWWorkspace;
} // namespace ATV::cpu::pw::internal

namespace ATV::cuda::pw::internal
{
class PeriodicDispersion;
} // namespace ATV::cuda::pw::internal

namespace ATV
{
namespace cuda
{
namespace pw
{

/// @brief Result type shared verbatim with the CPU method (energy in Ry).
using PWResult = ::ATV::cpu::pw::PWResult;

/// @brief Concrete plane-wave DFT method on CUDA.
///
/// Construction → `set_*` → `build(reference)` → `calc_energy(frame)`.
/// `last_result()` is valid after each `calc_energy()`. The object is safe to reuse
/// across AIMD / optimize steps.
///
/// A standalone call creates its device buffers and plans and frees them at
/// the end. Mounted on a parent driver, the method keeps them from one
/// evaluation to the next while the FFT grid, the sphere sizes and the band
/// count stay the same. Every evaluation still reads the geometry back,
/// assembles the plane-wave problem on the CPU, uploads its tables and
/// captures the SCF graph.
///
/// Where the SCF runs (CUDA 12.4 or later, built-in plan and criterion):
/// fixed and Fermi–Dirac occupations, restricted or collinear, on any k mesh,
/// run as one device graph that the host reads once at the end. Gaussian and
/// Methfessel–Paxton smearing, an added component or criterion, an older
/// runtime and HIP are stepped by the host: it waits for the eigenvalues of
/// every k-point and for the energy of every iteration, and the Fermi level,
/// the energy sum and the convergence test are computed on the CPU. Problem
/// assembly is always host work.
///
/// A standalone `calc_energy()` reports an unfinished SCF in `last_result().converged`.
/// `forces()`, `stress()` and every evaluation inside a parent driver throw
/// `std::runtime_error` instead and publish nothing.
struct PwLoopState;

class PW : public cuda::Driver<ATV::pw::Phase>, public cuda::DriverNode, public cpu::pw::PWParameters
{
  public:
    bool uses_electronic_frame() const override { return true; }
    /// @brief Plane-wave DFT using scalar norm-conserving providers.
    /// @param potentials One non-null provider per atomic number in the frame.
    /// @param ecut_ry Wavefunction cutoff [Ry].
    /// @param k_mesh Monkhorst-Pack mesh per dimension.
    /// @param xc Exchange-correlation functional with a device kernel: LSDA,
    ///        PZ81 (resident Gamma Fermi-Dirac or fixed spin) or the pure PBE
    ///        family (PBE, PBEsol, RevPBE, RPBE, PW86PBE).
    /// @param dispersion Dispersion term; default none. D2 and D3 depend on
    ///        geometry alone. TS also updates the SCF potential. It requires
    ///        a restricted Γ-point PBE ground state, Fermi–Dirac occupations,
    ///        norm-conserving UPF atomic densities (H through Ar) and the
    ///        built-in resident plan with its default criterion (CUDA 12.4 or
    ///        later). TS is standalone only: parent drivers reject it.
    /// @throws std::invalid_argument for any other functional, and as
    ///         `cpu::pw::PWParameters`.
    PW(std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>> potentials, double ecut_ry,
       int k_mesh, cpu::xc::XCType xc = cpu::xc::XCType::PBE, ATV::pw::Dispersion dispersion = {});
    ~PW() override;
    /// @brief Move an unattached method; a live Runtime binding rejects moves.
    PW(PW&&);
    PW& operator=(PW&&) = delete;
    PW(const PW&) = delete;
    PW& operator=(const PW&) = delete;

    /// @brief Validate Frame species against the element providers.
    /// @param reference Frame used to validate every atom's identity.
    /// @throws std::invalid_argument for missing or duplicate element providers.
    void build(const cpu::Frame& reference);

    /// @brief Plane-wave SCF at the frame's current geometry, on the GPU.
    ///
    /// Rejects every setting the device path cannot honour BEFORE any CUDA
    /// call or problem assembly, so an unsupported request costs nothing and
    /// names its own remedy.
    ///
    /// @param frame Atom positions [Å], types (Z), and simulation cell.
    /// @return Owned `PWResult` (valid until the next `calc_energy()`).
    /// @throws std::invalid_argument for an electron count that contradicts the
    ///         multiplicity, or (restricted fixed occupation only) an odd
    ///         valence-electron count.
    PWResult& calc_energy(const cpu::Frame& frame);

    /// @brief Same SCF as `calc_energy(const Frame&)`, then write `kEnergy` [eV].
    /// @param frame Geometry in, energy meta out.
    /// @return Owned `PWResult` (valid until the next `calc_energy()` or `calc_forces()`).
    PWResult& calc_energy(cpu::Frame& frame);

    /// @brief Device SCF plus analytic forces into `kAtom_f*` [eV/Å] and
    ///        `kEnergy` [eV].
    /// @param frame Geometry in, forces and energy out.
    /// @return The complete SCF result that produced the forces, including
    ///         convergence, iterations, occupations and k-point counts.
    /// @throws std::invalid_argument for unsupported settings, as in `calc_energy`.
    /// @throws std::runtime_error if the SCF does not converge.
    /// @throws std::invalid_argument if the NLCC force path does not support the
    ///         requested filling or k mesh. The previous result is preserved.
    PWResult& calc_forces(cpu::Frame& frame);

    /// @brief One reference SCF plus six-component cell stress.
    ///        Resident Gamma PZ81 uses certified final bands and analytic
    ///        stress for restricted and collinear Fermi–Dirac occupations
    ///        and for fixed collinear occupations, even with an empty
    ///        minority channel. Its signed continuation covers that limit.
    ///        Other LSDA and PBE-family Gamma RKS/UKS FD and nonempty
    ///        fixed cases use closed-form assembly within the qualified
    ///        XC domain. UKS floor or polarization cap hits there trigger
    ///        the numerical epilogue after both spin band solves.
    ///        Other domains use frozen-density NSCF strain differences
    ///        (h=2e-3). Neither path starts another reference SCF.
    ///        Returns σ [eV/Å³] and writes
    ///        `kStress` = σΩ [eV] and `kEnergy` [eV].
    /// @param frame Geometry in, stress and energy meta out.
    /// @return Intensive stress [eV/Å³], Voigt xx,yy,zz,xy,xz,yz.
    ///         `last_result()` describes the reference SCF of this stress call.
    /// @throws std::invalid_argument for unsupported settings, as in `calc_energy`.
    /// @throws std::runtime_error if the SCF does not converge.
    std::array<double, 6> calc_stress(cpu::Frame& frame);

    /// @brief Most recent SCF result.
    /// @return Owned `PWResult` (`energy` [Ry], `energy_ha` [Hartree]),
    ///         zero-initialised before the first solve. Input rejection
    ///         preserves the previous accepted result. Each electronic solve,
    ///         including one for forces or stress, resets the result when it
    ///         begins so a truncated solve cannot retain convergence or
    ///         occupation metadata from an earlier solve.
    const PWResult& last_result() const { return result_; }

    /// @brief Electronic energy/force/virial source for an outer CUDA Driver.
    bool provides_energy() const { return true; }
    bool provides_force() const { return true; }
    bool provides_system_stress() const { return true; }
    int default_budget() const override { return max_iter(); }

    /// @brief Mount stages on the parent's existing Backend and device Frame.
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;
    /// @brief Evaluate on the parent's execution, accumulating requested outputs.
    /// @throws std::runtime_error if the SCF does not converge in `budget`.
    int run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, int budget) override;
    /// @brief Detach stages without destroying the parent execution owner.
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

  protected:
    void validate_components() const override {}

  private:
    void require_loop_() const;
    void release_backend_();
    void drive_stages_(cuda::Context& ctx, cuda::Frame& frame, int budget);
    std::array<int, 2> prepare_(const cpu::Frame& geometry, cpu::pw::internal::PWSetup& problem,
                                cpu::pw::internal::PWWorkspace& workspace) const;
    enum class DerivativePublication
    {
        ordinary,
        device_committed
    };
    DerivativePublication evaluate_(const cpu::Frame& geometry, const cpu::pw::internal::PWSetup& problem,
                                    cpu::pw::internal::PWWorkspace& workspace,
                                    const std::array<int, 2>& spin_occupations, cuda::Context& ctx, cuda::Frame& frame,
                                    int budget, std::vector<std::array<double, 3>>* forces_out,
                                    std::array<double, 6>* stress_out, cuda::Frame* force_target = nullptr,
                                    bool* stress_kept = nullptr);
    /// @brief The SCF and its electronic derivatives (`evaluate_` without
    ///        the dispersion term).
    DerivativePublication evaluate_electronic_(const cpu::Frame& geometry, const cpu::pw::internal::PWSetup& problem,
                                               cpu::pw::internal::PWWorkspace& workspace,
                                               const std::array<int, 2>& spin_occupations, cuda::Context& ctx,
                                               cuda::Frame& frame, int budget,
                                               std::vector<std::array<double, 3>>* forces_out,
                                               std::array<double, 6>* stress_out, cuda::Frame* force_target,
                                               bool* stress_kept);
    friend class cpu::pw::internal::Derivatives;
    PWResult& evaluate_(const cpu::Frame& geometry, std::vector<std::array<double, 3>>* forces_out,
                        std::array<double, 6>* stress_out);

    bool built_ = false;
    PWResult result_;
    std::unique_ptr<PwLoopState> loop_;
    /// @brief Closed-form cell stress σ [eV/Å³] assembled with the last
    ///        standalone `calc_forces()` from the same final ensemble; `calc_stress()`
    ///        at an equal `SolveKey` returns it instead of another SCF.
    struct CachedStress
    {
        cpu::pw::internal::SolveKey key;
        std::array<double, 6> sigma;
    };
    std::optional<CachedStress> cached_stress_;
    /// @brief Device dispersion buffers, kept across calls (null without a
    ///        dispersion term).
    std::unique_ptr<internal::PeriodicDispersion> dispersion_device_;
    /// @brief Density, band and derivative workspaces of a mounted method.
    struct DeviceState;
    std::unique_ptr<DeviceState> device_;
};

} // namespace pw
} // namespace cuda
} // namespace ATV
