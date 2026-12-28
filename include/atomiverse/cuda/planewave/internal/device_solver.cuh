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
#include <array>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/cufft.h>
#include <complex>
#include <span>
#include <stdexcept>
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
    double mu, charge, beta, magnetization, band, entropy_energy;
    double lower, upper; // FD bisection bounds [Ha]
    double energy, previous, residual;
    double band_tolerance; ///< Current restricted Davidson threshold [Ha].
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
///       solver.bind_kpoint(ik);   // select cached β or rebuild into scratch
///       solver.solve(ws, max_dav);                 // ws.eigenvalues filled
///       solver.accumulate_density(weight, ws.omega);
///     den.collect(); den.mix(iter); den.reduce(vol);
/// @endcode
///
/// Internally all math is double precision (matching the CPU path, which runs
/// its FFT in double regardless of ATV_REAL).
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
    /// @brief Whether this solver already has the given construction values.
    ///        If so a mounted method reuses it: `bind_grids`, then
    ///        `build_kpoints` with the new geometry.
    bool fits(int fft_nx, int fft_ny, int fft_nz, int n_bands,
              cudaStream_t stream, double tolerance) const;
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
    /// A further call loads another geometry. Tables of an equal layout (the
    /// usual case for moving atoms in a fixed cell) are overwritten in place
    /// and the captured Davidson sweeps stay valid.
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
    /// Selects the packed β block when the mesh fits the setup budget.
    /// Larger meshes rebuild one sphere in shared scratch on the same stream.
    /// Neither path allocates, transfers data across PCIe or synchronizes.
    ///
    /// @param ik k-point index into the mesh (0-based).
    void bind_kpoint(int ik);

    /// @brief Block-Davidson diagonalization for the bound k-point,
    /// algorithmically identical to `cpu::pw::internal::DavidsonSolver::step`.
    /// A band converges at ‖R‖ < tolerance; the CPU tests ‖R‖² < tolerance²,
    /// the same predicate for nonnegative norms. Writes the host eigenvalues;
    /// band wavefunctions stay device-resident.
    ///
    /// The starting subspace is copied device→device from the table
    /// `build_kpoints` produced, so no O(n_G) array crosses PCIe here.
    ///
    /// @param eigenvalues Output eigenvalues for the bound k-point.
    /// @param max_iter Maximum Davidson expansion rounds (capped at 40).
    /// @param tolerance Band residual norm threshold [Ha]: the shared
    ///        `cpu::pw::internal::band_residual_target(tol)` or the current
    ///        `BandTolerance` value, exactly as the CPU solver receives it.
    /// @param reuse Enrich the independent seeds with this k-point's
    ///        previously stashed orbitals of channel `spin` from the same SCF
    ///        run (requires `ensure_ritz_cache()` covering that channel).
    /// @param spin Ritz-cache channel `reuse` reads: 0 restricted or α,
    ///        1 β.
    void solve(xt::xarray<AccReal>& eigenvalues, int max_iter, double tolerance,
               bool reuse, int spin);
    /// @brief `solve` at the constructor's residual threshold, without
    ///        warm-start guesses.
    void solve(xt::xarray<AccReal>& eigenvalues, int max_iter);
    /// @brief Fill a device spectrum and reduce charge, spin, band energy and
    ///        entropy into `state`, without a host read.
    /// @param spectrum Eigenvalues [Ha], ordered spin, k-point, band.
    /// @param occupations Output band occupations in the same order, in
    ///        [0, 2/channels] and without the k-point weight.
    /// @param state Device packet; an invalid filling sets `failure`.
    /// @param bands Bands per k-point and spin.
    /// @param channels 1 restricted, 2 collinear.
    /// @param electrons Valence electrons in the cell.
    /// @param width Fermi–Dirac width [Ha], unused for fixed occupations.
    /// @param stream CUDA stream of every launch.
    /// @param fixed_alpha Occupied bands of the first channel for fixed
    ///        occupations (electrons/2 for closed shells); −1 fills by
    ///        Fermi–Dirac.
    /// @param weights Device k-point weights summing to 1; null at one point.
    /// @param kpoints k-point count.
    static void fill_fermi(const double* spectrum, double* occupations,
                           FermiState* state, int bands, int channels,
                           int electrons, double width, cudaStream_t stream,
                           int fixed_alpha = -1,
                           const double* weights = nullptr, int kpoints = 1);
    /// @brief Launch a whole SCF run as one device graph (CUDA 12.4).
    ///
    /// The outer loop body builds the potentials, runs one conditional
    /// Davidson loop per spin and k-point, fills all bands together,
    /// accumulates and mixes the density and tests convergence. The host reads
    /// nothing until `retrieve_fermi()` or the owner of `destination` does.
    /// A further call replaces the graph of the previous run, whose result the
    /// host must have read.
    /// @param density Density owner on the same stream.
    /// @param channels 1 restricted, 2 collinear.
    /// @param electrons Valence electrons in the cell.
    /// @param width Fermi–Dirac width [Ha].
    /// @param volume Cell volume [Bohr³].
    /// @param ewald Ion–ion energy [Ha].
    /// @param tolerance Unmixed density residual norm to reach.
    /// @param budget Maximum SCF iterations.
    /// @param weights k-point weights, one per built k-point.
    /// @param destination Device packet to fill, or null for the solver's own.
    /// @param fixed_alpha As in `fill_fermi`.
    void enqueue_scf(DeviceDensity& density, int channels, int electrons,
                     double width, double volume, double ewald,
                     double tolerance, int budget,
                     std::span<const AccReal> weights, FermiState* destination,
                     int fixed_alpha);
    FermiState retrieve_fermi();
    /// @brief Occupations of the last graph sweep on the device, ordered spin,
    ///        k-point, band; null before `enqueue_scf`.
    const double* device_occupations() const { return d_occupations_; }

    /// Last spin FD occupations (spin, k-point, band), valid after standalone
    /// or frozen retrieval.
    std::span<const double> spin_occupations() const {
        return h_spin_occ_
                   ? std::span<const double>(
                         h_spin_occ_, std::size_t(2) * n_kpts_ * n_bands_)
                   : std::span<const double>{};
    }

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
    /// @brief Final-state density: every nonzero finite occupation
    ///        participates, including tails below the SCF accumulation
    ///        threshold.
    /// @param weight k-point weight (dimensionless).
    /// @param omega Cell volume [Bohr³].
    /// @param occupations Host band occupations, at most `n_bands`.
    /// @param coefficients Device band coefficients of the bound k-point,
    ///        `occupations.size()` column-major columns of `n_G(k)`; null
    ///        selects the Ritz vectors of the most recent `solve()` or
    ///        `load_ritz()`.
    void accumulate_final_density(AccReal weight, AccReal omega,
                                  std::span<const AccReal> occupations,
                                  const cufftDoubleComplex* coefficients);

    /// @brief Allocate the per-k Ritz cache (metallic density rebuild and
    ///        SCF warm starts).
    ///
    /// Call after `build_kpoints`. Size = spins·Σ_k n_G(k)·n_bands complex
    /// doubles. No-op if a cache with at least `spins` channels exists.
    /// @param spins Cache channels: 1 restricted, 2 collinear spin.
    void ensure_ritz_cache(int spins);

    /// @brief Device→device stash of the bound k-point's Ritz vectors.
    ///
    /// After `solve()`, copies `d_ritz_` into the packed cache for
    /// `bound_k_` and channel `spin`. Occupations that depend on the full
    /// Brillouin zone need every k's wavefunctions after the spectrum is known.
    /// @param spin Cache channel (0 restricted or α, 1 β).
    void stash_ritz(int spin);

    /// @brief Restore cached Ritz vectors for k-point `ik` into `d_ritz_`.
    ///
    /// Also rebinds the k-tables (`bind_kpoint`) so `ng_` / `d_idx_` match.
    /// @param ik k-point index (0-based).
    /// @param spin Cache channel (0 restricted or α, 1 β).
    void load_ritz(int ik, int spin);

    /// @brief Device pointer to the Ritz vectors stashed for one k-point.
    /// @param point k-point index (0-based).
    /// @param spin Cache channel (0 restricted or α, 1 β).
    /// @return n_bands column-major bands of that point's sphere length,
    ///         valid until the next `stash_ritz` or `upload_kpoints`.
    /// @throws std::logic_error before `ensure_ritz_cache` covers `spin` or
    ///         for an out-of-range point.
    const cufftDoubleComplex* cached_ritz(std::size_t point, int spin) const {
        if (!d_ritz_cache_ || point >= static_cast<std::size_t>(n_kpts_)
            || spin < 0 || spin >= ritz_spins_)
            throw std::logic_error("missing cached PW orbitals");
        return d_ritz_cache_ + spin * ritz_stride_
               + k_goff_.at(point) * n_bands_;
    }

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

    /// @brief Test hook: H·ψ for a host band block on the bound k-point
    /// (H2D → apply_h → D2H). Used by the band-parity diagnostics to
    /// compute residual norms of candidate eigenpairs.
    void apply_h_host(const std::complex<AccReal>* psi,
                      std::complex<AccReal>* hpsi, int columns = 1);

    /// @brief Fresh solve, then reapply the actual bound physical H, certify
    /// every band residual below @p tolerance (the CPU final-state check in
    /// pw_final_state.cpp uses the same target) and D2D-copy the block.
    /// @param eigenvalues Output eigenvalues for the bound k-point.
    /// @param out Destination block and residual scratch.
    /// @param tolerance Certified band residual norm [Ha]
    ///        (`cpu::pw::internal::band_residual_target(tol)`); the solve
    ///        itself stops at `final_band_solve_target(tolerance)`.
    /// @param max_iter Maximum Davidson expansion rounds.
    /// @return Completion flag and the largest residual/normalization error.
    FinalBandStatus solve_final_bands(xt::xarray<AccReal>& eigenvalues,
                                      FinalBandDestination out,
                                      double tolerance, int max_iter = 40);
    /// @brief Graph-capturable fresh solve plus device certification: the
    ///        spectrum, coefficients and status stay on the device.
    /// @param tolerance Certified band residual norm [Ha]; the solve stops at
    ///        `final_band_solve_target(tolerance, restricted_fixed)`.
    /// @param trial Optional device Ritz vectors from the preceding SCF.
    /// @param restricted_fixed Preserve fixed closed-shell guard digits.
    void enqueue_final_bands(FinalBandDestination out, double* spectrum,
                             FinalBandStatus* status, double tolerance,
                             const cufftDoubleComplex* trial = nullptr,
                             bool restricted_fixed = false);
    /// @brief rho_accum += weight·Σ_b f_b|ψ_b|²/Ω from a device band panel of
    ///        the bound k-point and device occupations.
    void accumulate_device_density(const cufftDoubleComplex* panel,
                                   const double* occupations, double volume,
                                   double weight = 1);

  private:
    void initialize_panel(int rounds, double tolerance,
                          const cufftDoubleComplex* guesses);
    void enqueue_solve(int max_iter, double tolerance,
                       const cufftDoubleComplex* guesses);
    void enqueue_norms(FinalBandDestination out);
    FinalBandStatus retrieve_norms(FinalBandDestination out, double tolerance);
    void capture_sweep();
    void enqueue_sweep();
    std::vector<cudaGraphExec_t> sweeps_;
    const double* swept_veff_ = nullptr; ///< Potential grid the sweeps read.
    double tolerance_;
    unsigned char* d_blas_work_ = nullptr;
    FinalBandStatus copy_final_bands(FinalBandDestination,
                                     std::span<const AccReal> eigenvalues,
                                     double tolerance);
    /// H·ψ for a device band block (cuFFT + V_eff + KB projectors): whole
    /// n_bands panels through the batched plan, the rest one band at a time.
    void apply_h(const cufftDoubleComplex* psi, cufftDoubleComplex* hpsi,
                 int columns);
    void inverse_panel(const cufftDoubleComplex* psi, int columns);
    void ensure_subspace_capacity(int ng, int cap);
    void free_sweeps() noexcept;
    void free_scf_graph() noexcept;
    void free_levels() noexcept;
    /// Release the packed per-k tables and null the views into them.
    void free_tables();
    /// Destroy every owned handle, buffer and stream; safe on a partially
    /// constructed solver (destructor and constructor failure path).
    void release() noexcept;

    int nx_, ny_, nz_, nr_;
    int n_bands_;
    void accumulate_fractional_density_(AccReal weight, AccReal omega,
                                        const AccReal* occupations, int count,
                                        bool exact,
                                        const cufftDoubleComplex* coefficients);

    int ng_ = 0;       ///< G-sphere size of the bound k-point.
    int n_proj_ = 0;   ///< KB projector columns (Σ_atoms Σ_proj (2l+1)).
    int n_sub0_ = 0;   ///< Initial subspace vectors of the bound k-point.
    int bound_k_ = -1; ///< k-point index bound by bind_kpoint(), −1 = none.
    int resident_blocks_ = 0; ///< Cooperative Jacobi grid limit.
    int cap_sub_ = 0;         ///< Allocated subspace capacity (vectors).
    int ng_cap_ = 0;          ///< Allocated per-vector length (G-sphere size).

    cudaStream_t stream_ = nullptr; ///< Non-default; see owns_stream_.
    bool owns_stream_ = false;      ///< True iff ctor created stream_.

    cufftHandle fft_plan_ = 0;
    cufftHandle panel_plan_ = 0;
    unsigned char* d_fft_work_ = nullptr;
    int* d_destinations_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    /// Second handle pinned to CUBLAS_POINTER_MODE_DEVICE for the residual
    /// norms. A separate handle avoids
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

    const cufftDoubleComplex* d_beta_ = nullptr; ///< Bound β matrix.

    void build_beta(int ik, cufftDoubleComplex* destination);
    // Empty offsets select one reusable sphere instead of the packed cache.
    std::vector<std::size_t> k_beta_offset_;
    cufftDoubleComplex* d_beta_storage_ = nullptr;
    cufftDoubleComplex* d_proj_c_ = nullptr; ///< Projector by trial column.

    // ── Packed per-k tables (owned), built once by build_kpoints(). ──
    // Indexed via the offset vectors; k_goff_ addresses per-(k,G) arrays,
    // k_coff_ per-(k,β-column), k_fgoff_ the concatenated radial f_G, and
    // k_soff_ the concatenated initial subspaces.
    int n_kpts_ = 0;
    double pref_ = 0; ///< 4π/√Ω, constant over k.
    std::vector<int> k_ng_, k_ncol_, k_nsub_;
    /// Extents of the allocated tables: G modes, β columns, radial values,
    /// seeds, β storage and widest column block. Zero without tables.
    std::array<std::size_t, 6> table_shape_{};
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
    // Each packed G mode contributes n_bands coefficients to the cache.
    cufftDoubleComplex* d_ritz_cache_ = nullptr;
    std::size_t ritz_stride_ = 0; ///< complex values per spin channel.
    int ritz_spins_ = 0;          ///< channels the cache holds.

    // Davidson buffers
    cufftDoubleComplex* d_sub_ = nullptr;   ///< subspace V (ng × cap_sub).
    cufftDoubleComplex* d_hsub_ = nullptr;  ///< H·V (ng × cap_sub).
    cufftDoubleComplex* d_ritz_ = nullptr;  ///< Ritz vectors (ng × nb).
    cufftDoubleComplex* d_hritz_ = nullptr; ///< H·Ritz (ng × nb).
    cufftDoubleComplex* d_hs_ = nullptr;
    double* d_eig_ = nullptr;
    cufftDoubleComplex* d_evd_work_ = nullptr;
    cufftDoubleComplex* d_work_ = nullptr; ///< ng scratch (R / δ).
    // Residual-expansion scalars, device-resident for a whole band step.
    double* d_nrm_ = nullptr; ///< ‖R‖, ‖precond‖, ‖δ‖, then guess norms.
    double* d_inv_ = nullptr; ///< [2]: guarded 1/‖precond‖, 1/‖δ‖.
    unsigned char* d_state_ = nullptr;
    double* d_spectrum_ = nullptr;
    // A conditional graph can block its launching thread on destruction.
    // Keep both handles until release, after derivative publication.
    cudaGraph_t run_ = nullptr;
    cudaGraphExec_t scf_graph_ = nullptr;
    std::size_t level_count_ = 0;     ///< Allocated levels in d_levels_.
    double* d_levels_ = nullptr;      ///< Levels, occupations, k-point weights.
    double* d_occupations_ = nullptr; ///< View into d_levels_.
    FermiState* d_fermi_ = nullptr;
    double* h_spin_occ_ = nullptr;
    FermiState* h_fermi_ = nullptr;
    bool owns_result_ = false; ///< The last graph wrote d_fermi_.
    cufftDoubleComplex* d_trial_ = nullptr;
    cufftDoubleComplex* d_hdelta_ = nullptr;
    cufftDoubleComplex* d_ovlp_ = nullptr; ///< cap scratch (⟨V|δ⟩).
};

} // namespace internal
} // namespace pw
} // namespace cuda
} // namespace ATV
