/// @file cuda/planewave/internal/device_solver.cuh
/// @brief Device-resident plane-wave band solver (block Davidson) and
///        density accumulator used by `cuda::pw::PW`.
///
/// Owned by the CUDA PW method object, never registered in any Driver Plan
/// (same internal-helper contract as `cuda::scf::internal::*`). All
/// per-band hot loops run on the GPU: H·ψ via cuFFT Z2Z + V_eff(r)
/// multiply + Kleinman-Bylander projector GEMMs, subspace algebra via
/// cuBLAS ZGEMM, and the dense subspace eigenproblem via bounded device
/// Jacobi sweeps. Expansion decisions and eigenvalue shifts stay on
/// device until the bound block's spectrum and status are retrieved.
/// All device work runs on a
/// non-default stream (owned or borrowed — see constructor).
///
/// CPU and CUDA use different Hermitian eigensolvers.
/// Eigenvalues agree to roundoff, but eigenvectors differ by a phase and,
/// inside a degenerate multiplet, by an arbitrary unitary rotation. The
/// density is invariant under both **provided a degenerate multiplet is not
/// split across the n_bands cut** — with fixed closed-shell occupations and a
/// gapped system it is not. Individual residual vectors do differ, so the
/// Davidson trajectory can diverge from the CPU one; the converged
/// eigenvalues are what is compared, not the path.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/g_vector.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/cufft.h>
#include <complex>
#include <span>
#include <vector>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {
struct PWKMesh; ///< Defined in cpu/planewave/internal/pw_setup.h.
} // namespace internal
} // namespace pw
} // namespace cpu

namespace cuda {
namespace pw {
namespace internal {

class DeviceDensity;

struct FermiState {
    double mu, charge, magnetization, band, entropy_energy;
    double energy, previous, residual;
    int iterations, failure;
    bool converged;
};

// Internal final-band destination: caller-owned device cache and residual work.
// No allocation or scientific array host transfer; host_norms is 2*bands scalars.
struct FinalBandDestination {
    int ng, bands;
    cufftDoubleComplex *coefficients, *residual_work;
    double* device_norms;
    std::span<double> host_norms;
    int expected_k = 0;
};
struct FinalBandStatus {
    bool complete = false;
    double max_residual_ha = 0, max_normalization_error = 0;
};
/// @brief GPU band solver for one plane-wave SCF run.
///
/// The real-space V_eff(r) it reads and the density accumulator it writes are
/// **owned by `internal::DeviceDensity`** and borrowed through `bind_grids`,
/// so neither crosses PCIe during the SCF. Lifecycle:
/// @code
///   solver.bind_grids(den.density_accumulator(),      // once per run
///                     den.effective_potential());
///   solver.build_kpoints(prob);                       // once per run
///   for each SCF iteration:
///     den.hartree(); den.exchange_correlation(); den.assemble_veff();
///     den.zero_accumulator();
///     for each k-point ik:
///       solver.bind_kpoint(ik);   // pointer swap + one β launch
///       solver.solve(ws, max_dav);                 // ws.eigenvalues filled
///       solver.accumulate_density(weight, ws.omega);
///     den.collect(); den.mix(iter); den.reduce(vol);
/// @endcode
///
/// Internally all math is double precision (matching the CPU path, which
/// runs FFTW in double regardless of ATV_REAL).
class DeviceBandSolver {
  public:
    /// @param fft_nx,fft_ny,fft_nz Dense c2c FFT grid dims (ws.fft_n*).
    /// @param n_bands Number of bands to solve per k-point.
    /// @param stream  CUDA stream for every kernel / cuFFT / cuBLAS
    ///                call. Pass `DeviceDensity::stream()` from the
    ///                production SCF so density and band sides share one
    ///                serial chain. If null, this object creates and owns a
    ///                non-default stream (diagnostics / unit tests).
    DeviceBandSolver(int fft_nx, int fft_ny, int fft_nz, int n_bands,
                     cudaStream_t stream = nullptr, double tolerance = 1e-6);
    ~DeviceBandSolver();
    DeviceBandSolver(const DeviceBandSolver&) = delete;
    DeviceBandSolver& operator=(const DeviceBandSolver&) = delete;

    /// @brief Stream every band-side launch uses (never the default stream).
    cudaStream_t stream() const { return stream_; }

    /// @brief Bind the device grids owned by `internal::DeviceDensity`.
    ///
    /// The solver reads V_eff(r) and writes the density accumulator in place;
    /// it owns neither buffer and never copies them across PCIe. Must be
    /// called once per SCF run, before the first `solve()`.
    ///
    /// @param d_rho_accum Real-space density accumulator, nr doubles (device).
    /// @param d_veff_r    Real-space effective potential, nr doubles (device)
    ///                    [Hartree].
    void bind_grids(double* d_rho_accum, const double* d_veff_r);

    /// @brief Build every per-k-point table on device, once per run.
    ///
    /// Everything this uploads is a pure function of the geometry — the
    /// G→FFT index map, T(G), q = k+G, the KB projector descriptors and
    /// radial f_G, and the initial Davidson subspace (`init_subspace`, which
    /// reads the k-point operators, ionic positions and any trial orbitals). None of it depends
    /// on V_eff or ρ, so rebuilding it per SCF iteration — as the loop did
    /// before — was repeating identical work `max_iter` times.
    ///
    /// Device cost is \f$\sum_k\f$ over the k-spheres; `bind_kpoint` then
    /// allocates nothing and copies nothing across PCIe. The total is checked
    /// against free device memory and throws a message naming the figure
    /// rather than surfacing a bare cudaMalloc failure.
    ///
    /// @param mesh Assembled wavefunction modes and operator tables.
    /// @param positions Ionic positions [Bohr] in projector order.
    /// @param volume Cell volume [Bohr³].
    /// @param trial Optional trial wavefunctions.
    void build_kpoints(const cpu::pw::internal::PWKMesh& mesh,
                       std::span<const Vec3> positions, AccReal volume,
                       const xt::xarray<std::complex<AccReal>>& trial);

    /// @brief Select a k-point built by `build_kpoints`.
    ///
    /// Moves pointers into the packed tables and relaunches the β build
    /// kernel from already-resident inputs. No allocation, no host↔device
    /// copy, no synchronization. β itself is recomputed rather than cached
    /// because it is the one \f$O(n_G n_\mathrm{proj})\f$ array here, and
    /// caching it over all k would dominate device memory on any real cell.
    ///
    /// @param ik k-point index into the mesh (0-based).
    void bind_kpoint(int ik);

    /// @brief Block-Davidson diagonalization for the bound k-point,
    /// algorithmically identical to `cpu::pw::internal::DavidsonSolver::step`,
    /// using the configured residual threshold. Writes the host eigenvalues;
    /// band wavefunctions stay device-resident.
    ///
    /// The starting subspace is copied device→device from the table
    /// `build_kpoints` produced, so no O(n_G) array crosses PCIe here.
    ///
    /// @param eigenvalues Output eigenvalues for the bound k-point.
    /// @param max_iter Maximum Davidson expansion rounds (capped at 40).
    void solve(xt::xarray<AccReal>& eigenvalues, int max_iter);
    static void fill_fermi(const double* spectrum, double* occupations,
                           FermiState* state, int bands, int channels,
                           int electrons, double width, cudaStream_t stream);
    /// Fill the occupied prefix of each fixed-spin spectrum, without entropy.
    static void fill_fixed_spin(const double* spectrum, double* occupations,
                                FermiState* state, int bands, int alpha, int beta,
                                cudaStream_t stream);
    void enqueue_scf(DeviceDensity& density, int channels, int electrons,
                       double width, double volume, double ewald,
                       double tolerance, int budget, FermiState* destination,
                       int fixed_alpha = -1);
    FermiState retrieve_scf();

    /// @brief rho_accum += weight·occ·|ψ_b(r)|²/Ω over the first `n_occ`
    /// bands of the most recent solve(). Restricted closed-shell default is
    /// `n_occ = n_bands`, `occ = 2`. Collinear spin uses `occ = 1` and
    /// `n_occ = N_σ`. Writes the borrowed accumulator; the buffer is zeroed
    /// by `DeviceDensity::zero_accumulator()`.
    void accumulate_density(AccReal weight, AccReal omega, int n_occ,
                            double occ = 2.0);

    /// @brief Closed-shell convenience: occupy every band with f = 2.
    void accumulate_density(AccReal weight, AccReal omega) {
        accumulate_density(weight, omega, n_bands_, 2.0);
    }

    /// @brief Fractional occupations: ρ += Σ_b weight·occ[b]·|ψ_b|²/Ω.
    ///
    /// Restricted metallic smear uses `occ[b] ∈ [0, 2]`. Band wavefunctions
    /// come from the most recent `solve()` or `load_ritz()`. Empty bands
    /// (`|occ| < 1e-14`) skip the FFT.
    ///
    /// @param weight  k-point weight (dimensionless).
    /// @param omega   Cell volume [Bohr³].
    /// @param occ     Host array of length `n_use` (band occupations).
    /// @param n_use   Number of bands to accumulate (`≤ n_bands`).
    void accumulate_density(AccReal weight, AccReal omega, const AccReal* occ,
                            int n_use);
    // Final-state density: every nonzero finite occupation participates,
    // including tails below the legacy SCF accumulation threshold.
    void accumulate_final_density(AccReal weight, AccReal omega,
                                  std::span<const AccReal> occupations);

    /// @brief Allocate the per-k Ritz cache (metallic multi-k density rebuild).
    ///
    /// Call after `build_kpoints`. Size = Σ_k n_G(k)·n_bands complex doubles.
    /// No-op if already allocated for this run.
    void ensure_ritz_cache(int channels = 1);

    /// @brief Device→device stash of the bound k-point's Ritz vectors.
    ///
    /// After `solve()`, copies `d_ritz_` into the packed cache for
    /// `bound_k_`. Occupations that depend on the full Brillouin zone need
    /// every k's wavefunctions after the spectrum is known.
    void stash_ritz(int channel = 0);

    /// @brief Restore cached Ritz vectors for k-point `ik` into `d_ritz_`.
    ///
    /// Also rebinds the k-tables (`bind_kpoint`) so `ng_` / `d_idx_` match.
    /// @param ik k-point index (0-based).
    void load_ritz(int ik, int channel = 0);

    /// @brief Add Kleinman–Bylander nonlocal Hellmann–Feynman forces for the
    ///        most recent `solve()` on the bound k-point into a device force
    ///        buffer.
    ///
    /// Mirrors `cpu::pw::internal` `accumulate_nl_forces_k`.
    /// \(F_{I\alpha} += 2 D\, w\, f \,\mathrm{Im}(c^* s_\alpha)\) with
    /// \(c=\sum_G \beta^* \psi\), \(s_\alpha=\sum_G q_\alpha \beta^* \psi\).
    /// Restricted closed shell: `n_occ = n_bands`, `occ = 2`. Collinear
    /// spin: call once per channel with `n_occ = N_σ` and `occ = 1`.
    /// Metallic smear: use the per-band overload with \(f_b\in[0,2]\).
    ///
    /// @param weight   k-point weight (dimensionless).
    /// @param n_atoms  Atom count; must match the problem geometry.
    /// @param d_forces Device buffer of length `3 * n_atoms` [Hartree/Bohr],
    ///                 accumulated with `atomicAdd` (caller zeros once).
    /// @param n_occ    Occupied bands to include (`≤ n_bands`); default all.
    /// @param occ      Band occupation factor (2 restricted / 1 spin-orbital).
    /// @throws std::runtime_error if no k-point is bound or no Ritz vectors.
    void accumulate_nl_forces(double weight, int n_atoms, double* d_forces,
                              int n_occ = -1, double occ = 2.0);

    /// @brief Nonlocal forces with per-band occupations \(f_b\) (metallic smear).
    ///
    /// Same KB Hellmann–Feynman form as the scalar overload; each band uses
    /// `pref = weight · occ[b]`. Bands with `|occ[b]| < 1e-14` are skipped.
    ///
    /// @param weight   k-point weight (dimensionless).
    /// @param n_atoms  Atom count.
    /// @param d_forces Device force buffer [Hartree/Bohr].
    /// @param occ      Host array of length `n_use` with \(f_b\in[0,2]\).
    /// @param n_use    Number of bands (≤ `n_bands`).
    void accumulate_nl_forces(double weight, int n_atoms, double* d_forces,
                              const double* occ, int n_use);

    /// @brief Test hook: H·ψ for one host vector on the bound k-point
    /// (H2D → apply_h → D2H). Used by the band-parity diagnostics to
    /// compute residual norms of candidate eigenpairs.
    void apply_h_host(const std::complex<AccReal>* psi,
                      std::complex<AccReal>* hpsi);

    // Reapply the actual bound physical H, certify the configured
    // residual policy, then D2D-copy the completed block. No new solver flag.
    FinalBandStatus solve_final_bands(xt::xarray<AccReal>& eigenvalues,
                                      FinalBandDestination, int max_iter = 40);
    void enqueue_final_bands(FinalBandDestination out, double* spectrum,
                             FinalBandStatus* status);
    void accumulate_device_density(const cufftDoubleComplex* panel,
                                   const double* occupations, double volume);

  private:
    void initialize_panel(int rounds, const int* iteration = nullptr, int spin = 0);
    void enqueue_solve(int max_iter);
    void enqueue_norms(FinalBandDestination out);
    FinalBandStatus retrieve_norms(FinalBandDestination out);
    void capture_sweep();
    void enqueue_sweep();
    std::vector<cudaGraphExec_t> sweeps_;
    double tolerance_;
    unsigned char* d_blas_work_ = nullptr;
    FinalBandStatus copy_final_bands(FinalBandDestination,
                                     std::span<const AccReal> eigenvalues);
    /// H·ψ for one vector or a full device panel (cuFFT + V_eff + KB projectors).
    void apply_h(const cufftDoubleComplex* psi, cufftDoubleComplex* hpsi,
                 int columns = 1);
    void inverse_panel(const cufftDoubleComplex* psi, int columns);
    void ensure_subspace_capacity(int ng, int cap);
    /// Release the packed per-k tables and null the views into them.
    void free_tables();

    int nx_, ny_, nz_, nr_;
    int n_bands_;
    void accumulate_fractional_density_(AccReal weight, AccReal omega,
                                        const AccReal* occupations, int count,
                                        bool exact);

    int ng_ = 0;       ///< G-sphere size of the bound k-point.
    int n_proj_ = 0;   ///< KB projector columns (Σ_atoms Σ_proj (2l+1)).
    int n_sub0_ = 0;   ///< Initial subspace vectors of the bound k-point.
    int bound_k_ = -1; ///< k-point index bound by bind_kpoint(), −1 = none.
    int cap_sub_ = 0;  ///< Allocated subspace capacity (vectors).
    int ng_cap_ = 0;   ///< Allocated per-vector length (G-sphere size).

    cudaStream_t stream_ = nullptr; ///< Non-default; see owns_stream_.
    bool owns_stream_ = false;      ///< True iff ctor created stream_.

    cufftHandle fft_plan_ = 0;
    cufftHandle panel_plan_ = 0;
    unsigned char* d_fft_work_ = nullptr;
    int* d_destinations_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    /// Second handle pinned to CUBLAS_POINTER_MODE_DEVICE for the residual
    /// norms and their reciprocal scales. A separate handle rather than
    /// toggling `blas_`: the mode also governs GEMM's alpha/beta, and a
    /// throw between set and reset would leave the shared handle wrong.
    cublasHandle_t blas_dev_ = nullptr;

    // Dense-grid buffers
    cufftDoubleComplex* d_grid_ = nullptr; ///< nr × n_bands_ c2c workspace.
    // Borrowed from internal::DeviceDensity — never allocated or freed here.
    double* rho_accum_ = nullptr;    ///< nr density accumulator (device).
    const double* veff_r_ = nullptr; ///< nr V_eff(r) [Hartree] (device).

    // ── Views into the packed tables below, moved by bind_kpoint(). ──
    // NOT owned: never pass these to device_free().
    const int* d_idx_ = nullptr;      ///< G → flat FFT-grid index (bound k).
    const double* d_tg_ = nullptr;    ///< T(G) kinetic diagonal (bound k).
    const double* d_betad_ = nullptr; ///< per-column KB strength D (bound k).
    const cufftDoubleComplex* d_sub0_ =
        nullptr; ///< initial subspace (bound k).

    // Owned, sized to the largest k-sphere; contents rebuilt per bind_kpoint.
    cufftDoubleComplex* d_beta_ = nullptr;   ///< β matrix (ng × n_proj_).
    cufftDoubleComplex* d_proj_c_ = nullptr;

    // ── Packed per-k tables (owned), built once by build_kpoints(). ──
    // Indexed via the offset vectors; k_goff_ addresses per-(k,G) arrays,
    // k_coff_ per-(k,β-column), k_fgoff_ the concatenated radial f_G, and
    // k_soff_ the concatenated initial subspaces.
    int n_kpts_ = 0;
    double pref_ = 0; ///< 4π/√Ω, constant over k.
    std::vector<int> k_ng_, k_ncol_, k_nsub_;
    std::vector<std::size_t> k_goff_, k_coff_, k_fgoff_, k_soff_;
    int* d_idx_all_ = nullptr;
    double* d_tg_all_ = nullptr;
    double* d_qx_all_ = nullptr; ///< q = k+G, x component [Bohr⁻¹].
    double* d_qy_all_ = nullptr;
    double* d_qz_all_ = nullptr;
    int* d_cl_all_ = nullptr;    ///< β column: l.
    int* d_cm_all_ = nullptr;    ///< β column: m.
    int* d_co_all_ = nullptr;    ///< β column: offset into this k's f_G block.
    int* d_cn_all_ = nullptr;    ///< β column: length of its f_G run.
    int* d_cia_all_ = nullptr;   ///< β column: atom index (force reduction).
    double* d_cd_all_ = nullptr; ///< β column: KB strength D.
    double* d_cp_all_ = nullptr; ///< β column: atom position (3 per column).
    double* d_fg_all_ = nullptr; ///< concatenated radial f_G.
    cufftDoubleComplex* d_sub0_all_ = nullptr; ///< concatenated subspaces.

    // Packed Ritz cache for multi-k metallic occupations (optional).
    // Indexed by k_ritz_off_[ik]; each block is n_G(k) × n_bands column-major.
    std::vector<std::size_t> k_ritz_off_;
    std::vector<unsigned char> saved_ritz_;
    int cache_channels_ = 0;
    std::size_t cache_stride_ = 0;
    cufftDoubleComplex* d_ritz_cache_ = nullptr;

    // Davidson buffers
    cufftDoubleComplex* d_sub_ = nullptr;   ///< subspace V (ng × cap_sub).
    cufftDoubleComplex* d_hsub_ = nullptr;  ///< H·V (ng × cap_sub).
    cufftDoubleComplex* d_ritz_ = nullptr;  ///< Ritz vectors (ng × nb).
    cufftDoubleComplex* d_hritz_ = nullptr; ///< H·Ritz (ng × nb).
    cufftDoubleComplex* d_hs_ = nullptr;
    double* d_eig_ = nullptr;
    cufftDoubleComplex* d_evd_work_ = nullptr;
    cufftDoubleComplex* d_work_ = nullptr;     ///< ng scratch for nonlocal forces.
    // Residual-expansion scalars, device-resident for a whole band step.
    double* d_nrm_ = nullptr; ///< [bands][3]: ‖R‖, ‖precond‖, ‖δ‖.
    double* d_inv_ = nullptr; ///< Guarded 1/‖δ‖ after projection.
    unsigned char* d_state_ = nullptr;
    double* d_spectrum_ = nullptr;
    double* d_levels_ = nullptr;
    FermiState* d_fermi_ = nullptr;
    FermiState* h_fermi_ = nullptr;
    cufftDoubleComplex* d_trial_ = nullptr;
    cufftDoubleComplex* d_hdelta_ = nullptr;
    cufftDoubleComplex* d_ovlp_ = nullptr; ///< cap scratch (⟨V|δ⟩).
};

} // namespace internal
} // namespace pw
} // namespace cuda
} // namespace ATV
