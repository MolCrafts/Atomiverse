#pragma once
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include "atomiverse/cuda/planewave/internal/frozen_operator_virial.cuh"
#include <memory>
#include <optional>
namespace ATV::cuda::pw::internal
{
struct FrozenDerivativeCertificate
{
    double max_antisymmetric_ha = 0, density_mismatch_squared = 0;
    int finite = 1, reference_unchanged = 1;
};
// Pure device reduction: no allocations, copies or synchronization.
void certify_frozen_derivatives(const FrozenOperatorVirial* terms, const double* forces,
                                const cufftDoubleComplex* reference, const cufftDoubleComplex* current,
                                const cufftDoubleComplex* orbital, int ng0, int atoms, bool force, bool stress,
                                FrozenDerivativeCertificate* out, double force_scale, double hartree_ev, double volume,
                                cudaStream_t /*stream*/);
// `unconverged`: the resident SCF of this packet stopped at its iteration
// limit. No derivative was published, to the host or to the parent frame.
enum class FrozenFinishResult
{
    complete,
    unsupported_domain,
    unconverged
};
struct FrozenSpinDomainInput
{
    const double* rho[2]{};
    const double* gradient[2][3]{};
    int count = 0;
    bool gga = false;
    bool pz81 = false;
};
struct FrozenSpinDomainStatus
{
    double minimum[2]{}, max_abs_zeta = 0;
    unsigned violations = 0, finite = 1;
};
// No allocation, transfers or synchronization. Inputs are the raw orbital XC
// quadrature already owned for stress; caller owns one scalar status packet.
void classify_frozen_spin_domain(FrozenSpinDomainInput /*input*/, FrozenSpinDomainStatus* /*output*/,
                                 cudaStream_t /*stream*/);
struct FixedSpinOccupations
{
    int alpha = 0, beta = 0;
};
// Collinear spin request: fixed per-channel band counts, or (empty) one
// Fermi–Dirac chemical potential shared by both channels.
struct CollinearSpin
{
    std::optional<FixedSpinOccupations> fixed;
};
struct FrozenFunctionalOutcome
{
    FinalBandStatus auxiliary;
    double auxiliary_mu_ha = 0, auxiliary_entropy = 0, auxiliary_electron_count = 0;
    FrozenDerivativeCertificate certificate;
    std::size_t explicit_device_bytes = 0;
    bool forces_requested = false, stress_requested = false, computed = false, published = false;
    FrozenSpinDomainStatus spin_domain{};
    bool spin_domain_evaluated = false, legacy_fallback = false;
    int spin_channels = 1;
    std::array<FinalBandStatus, 2> spin_auxiliary{};
    std::array<double, 2> spin_device_f_count{}, spin_orbital_electrons{}, spin_rho_G0_electrons{};
    bool fixed_spin_prefix_exact = false;
};
// Method-private bounded read-only views. Buffers are owned by this workspace;
// all views expire before solver/density/borrowed stream destruction. Never Frame state.
struct FrozenCandidateView
{
    FrozenBandDeviceView orbitals{};
    const cufftDoubleComplex *reference_density = nullptr, *orbital_density = nullptr;
    const FrozenOperatorVirial* terms = nullptr; //7 only when stress requested
    const double* forces = nullptr;              //3N only when forces requested
    FrozenFunctionalOutcome outcome;
    std::array<const cufftDoubleComplex*, 2> reference_spin_density{}, orbital_spin_density{};
    std::optional<FixedSpinOccupations> fixed_spin;
    int live_bands = 0;
};
// Multi-k restricted FD uses the last SCF Ritz cache and global occupations.
// Gamma (RKS fixed/FD, UKS fixed or FD with one shared chemical potential)
// performs a fresh final band sweep with Hpsi certification.
// No profile knobs, diagnostic callbacks or SCF loop. The supported analytic
// branch performs no orbital/density host readback; requested host-output
// boundaries remain explicit. A finite unsupported XC domain delegates to the
// inherited numerical epilogues with their host readbacks and staged F/W H2D.
class FrozenFunctionalWorkspace
{
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    // `previous` is a finished workspace of an earlier geometry. Its buffers,
    // FFT plans and BLAS handle are taken over where they still fit.
    FrozenFunctionalWorkspace(const cpu::Frame& /*f*/, const cpu::pw::internal::PWIons& /*ions*/,
                              const cpu::pw::internal::GVectorList& density_modes,
                              const cpu::pw::internal::PWKMesh& /*mesh*/, int bands, cpu::xc::XCType /*type*/,
                              electronic::Smearing /*kind*/, double width_ha, std::optional<CollinearSpin> /*spin*/,
                              cudaStream_t /*stream*/, bool forces, bool stress, double band_tolerance,
                              std::unique_ptr<FrozenFunctionalWorkspace> previous = nullptr);
    ~FrozenFunctionalWorkspace();
    FermiState* scf_destination();
    [[nodiscard]] FermiState scf_result() const;
    FrozenFinishResult finish(DeviceDensity& /*den*/, DeviceBandSolver& /*solver*/, const cpu::pw::PWResult& /*r*/,
                              std::vector<std::array<double, 3>>* host_force, std::array<double, 6>* host_stress,
                              cuda::Frame* parent, std::span<const AccReal> occupations);
    // Finite unsupported domains use the inherited numerical epilogues with
    // the same accepted solve. Stage all completed legacy candidates first;
    // this method validates and commits them together, never another SCF.
    void commit_fallback(DeviceDensity& /*den*/, const cpu::pw::PWResult& /*result*/,
                         const std::vector<std::array<double, 3>>& force_ev, const std::array<double, 6>& sigma_ev_ang3,
                         cuda::Frame* parent);
    [[nodiscard]] FrozenCandidateView candidate() const;
};
} // namespace ATV::cuda::pw::internal
