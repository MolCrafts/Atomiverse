/// @file cuda/planewave/internal/device_density.cuh
/// @brief Device-resident density-side state of the plane-wave SCF —
///        ρ(G), V_H, V_xc, V_eff, the Pulay history and the per-iteration
///        energy/residual reductions.
///
/// Owned by `cuda::pw::PW`, never registered in any Driver Plan (same
/// internal-helper contract as `cuda::scf::internal::*`). One method per CPU
/// stage helper — the SCF order is composed by `PW::calc_energy`, not hidden here.
///
/// A mounted method keeps this object between evaluations and refills it with
/// `reset` while the shape stays the same.
///
/// Every buffer is sized ONCE from the density sphere `prob.gv0.count()` and
/// the FFT grid `ws.nr` / `ws.nc`. It never reads `ws.n_g`, which the SCF loop
/// rebinds to the wavefunction sphere around every band solve.
///
/// After construction the host `PWWorkspace` arrays (rho_G, V_H_G, V_xc_G,
/// V_eff_r, …) are NEVER updated again: the host copies hold the initial
/// atomic density only. The host side of the loop may read `ws` solely for
/// per-k table binding and for `ws.E_xc` (written back from `reduce()` so the
/// shared `log_iteration_energy` formatter keeps working).
///
/// Stream: construction borrows the parent stream or creates one non-default
/// `cudaStream_t`, and runs every
/// density-side kernel, cuFFT transform and cuBLAS call on it. The band
/// solver borrows the same stream via `stream()` so density and band work
/// stay strictly ordered without events.
///
/// NUMERICAL PARITY CONTRACT vs `cpu::pw::PW`
/// ------------------------------------------
/// The device path is algorithmically identical to the CPU stage helpers
/// (`PoissonSolver`, `XCBuilder` with LSDA or a pure PBE-family functional,
/// `VeffBuilder`, `DensityBuilder::finish`, `pulay_mix`, `ConvergenceCheck`,
/// `iteration_energy`), including every cutoff, floor and G = 0 special case.
/// It is deliberately NOT bit-exact against the CPU:
///   * cuFFT and the CPU FFT use different butterfly orders, so ρ(r) / V_eff(r)
///     and everything downstream differ at the ~1e-15 relative level.
///   * Reductions here are fixed-geometry trees; the CPU sums serially. Tree
///     summation carries √N·ε error against the CPU's N·ε, i.e. the device is
///     slightly MORE accurate, not less.
///   * libdevice and libm transcendentals differ by ≲ 1 ulp (see xc_lda.cu).
/// Each device reduction IS bitwise reproducible run-to-run for a fixed
/// `nr` / `n_g`, because the launch geometry and therefore the summation
/// partition are fixed constants, not functions of the problem size.
/// The one catastrophic-cancellation site of the energy expression,
/// `e_one = e_band − 2·e_h − e_xc_int`, stays on the host in the CPU's exact
/// arithmetic order and is never reassociated on device.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/planewave/internal/fft.cuh"
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cufft.h>
#include <complex>
#include <stdexcept>
#include <vector>

namespace ATV::cuda::pw::internal
{

/// @brief Which device G-sphere array a diagnostic readback should fetch.
enum class GField
{
    rho,       ///< ρ(G) [Bohr⁻³]
    v_hartree, ///< V_H(G) [Hartree]
    v_xc,      ///< V_xc(G) [Hartree]
    v_loc,     ///< V_loc(G) incl. structure factor [Hartree]
    v_eff,     ///< V_eff(G) [Hartree]
};

// Borrowed immutable spin fields. Valid only while this density owner and its
// stream remain live; no transfer or allocation occurs when obtaining the view.
struct SpinDensityDeviceView
{
    const cufftDoubleComplex* rho[2];
    int count;
    cudaStream_t stream;
};

class TsDispersion;

/// @brief Device-resident density-side buffers and stages of one PW SCF run.
class DeviceDensity
{
  public:
    /// @brief Per-iteration scalars produced by the device reductions.
    struct IterationScalars
    {
        double e_xc = 0;     ///< E_xc = Σ_r ρ ε_xc dV [Hartree].
        double e_h = 0;      ///< Ω Σ_G ½ Re[ρ*(G) V_H(G)] [Hartree].
        double e_xc_int = 0; ///< Ω Σ_G Re[ρ*(G) V_xc(G)] [Hartree].
        double e_loc = 0;    ///< Ω Σ_G Re[ρ*(G) V_loc(G)] [Hartree].
        double resid = 0;    ///< ‖ρ − ρ_old‖₂ after mixing [Bohr⁻³].
    };

    /// @brief Allocate and seed every density-side device buffer.
    ///
    /// Uploads (once per run, never per iteration): the density-sphere Miller
    /// indices h/k/l, |G|², the complex V_loc(G), the initial ρ(G), and — for a GGA functional — the Cartesian G
    /// components feeding the spectral ∇ρ / divergence passes.
    ///
    /// @param grid        Assembled density modes, local potential and volume.
    /// @param initial_density Initial density coefficients in grid order.
    /// @param mix_beta    Density mixing parameter (dimensionless).
    /// @param pulay_depth Pulay history window ≥ 1 (dimensionless).
    /// @param xc          Functional `exchange_correlation()` evaluates. Only
    ///                    LSDA and the pure PBE family (PBE, PBEsol, RevPBE,
    ///                    RPBE, PW86PBE) have device kernels; anything else throws.
    /// @param spin_polarized Collinear UKS (nspin=2). Supports LSDA and the
    ///                    pure PBE-family spin GGAs; seeds ρ_↑/ρ_↓
    ///                    from the atomic total density with fractions
    ///                    n_alpha/n_elec and n_beta/n_elec.
    /// @param n_alpha     Occupied ↑ bands (spin path only; may be 0).
    /// @param n_beta      Occupied ↓ bands (spin path only; may be 0).
    /// @param n_elec      Valence electron count used for the spin seed.
    /// @param borrowed_stream Parent execution stream; null creates an owned one.
    /// @throws std::invalid_argument if `pulay_depth < 1`, the problem has
    ///         an empty G-sphere / FFT grid, or `xc` has no device kernel.
    /// @throws std::runtime_error on any CUDA / cuFFT / cuBLAS failure.
    DeviceDensity(cpu::pw::internal::PWGridView grid, std::span<const std::complex<AccReal>> initial_density,
                  double mix_beta, int pulay_depth, cpu::xc::XCType xc, bool spin_polarized = false, int n_alpha = 0,
                  int n_beta = 0, int n_elec = 0, cudaStream_t borrowed_stream = nullptr);
    ~DeviceDensity();
    /// @brief Whether `reset` can load this problem into the live buffers.
    /// @param grid Assembled problem.
    /// @param pulay_depth Pulay history window.
    /// @param xc Functional.
    /// @param spin_polarized Collinear channels.
    /// @param stream Execution stream the caller will use.
    bool fits(const cpu::pw::internal::PWGridView& grid, int pulay_depth, cpu::xc::XCType xc, bool spin_polarized,
              cudaStream_t stream) const;
    /// @brief Load another problem of the same shape: uploads the sphere, the
    ///        local potential, the core and the density seed and forgets the
    ///        mixing history. Allocates nothing. Parameters are those of the
    ///        constructor. Waits for the stream once; call it outside the SCF.
    /// @throws std::invalid_argument if the shape differs (see `fits`).
    void reset(cpu::pw::internal::PWGridView grid, std::span<const std::complex<AccReal>> initial_density,
               double mix_beta, int n_alpha = 0, int n_beta = 0, int n_elec = 0);
    DeviceDensity(const DeviceDensity&) = delete;
    DeviceDensity& operator=(const DeviceDensity&) = delete;

    /// @brief V_H(G) = 4π ρ(G)/|G|², G = 0 zeroed [Hartree].
    ///        Mirrors `cpu::pw::internal::PoissonSolver::step`, same
    ///        |G|² < 1e-16 floor. Spin path: call `sync_total_rho()` first.
    void hartree();

    /// @brief ρ(G)→ρ(r), V_xc(r)/ε_xc(r), E_xc, then V_xc(G) [Hartree].
    ///        Mirrors `cpu::pw::internal::XCBuilder::step(ws, xc)` for the
    ///        constructor's functional, including the ρ < 1e-12 cutoff and
    ///        zeroing Im[V_xc(G = 0)]. For a PBE-family GGA, transform
    ///        i G ρ(G) to gradients, evaluate the local potential and flux,
    ///        then project their four transforms as v_rho(G) − i G·flux(G).
    ///        Restricted path only — collinear uses `exchange_correlation_spin`.
    ///        With a core correction XC sees ρ(G) + ρ_c(G); the double
    ///        counting in `reduce` stays valence-only (CPU `XCBuilder`).
    void exchange_correlation();

    /// @brief Collinear spin XC: ρ_σ(G)→ρ_σ(r), V_xc^σ / ε_xc / E_xc /
    ///        V_xc_σ(G) and e_xc_int_spin. Mirrors `XCBuilder::step_spin`
    ///        for LSDA and the pure PBE-family spin GGAs (spectral
    ///        ∇ρ_σ + flux divergence). With a core correction each channel
    ///        sees ρ_σ + ρ_c/2; e_xc_int_spin stays valence-only.
    void exchange_correlation_spin();

    /// @brief Final-state XC fields of a nonlinear core correction.
    struct CoreXc
    {
        /// XC input ρ_σ + ρ_c/2 per channel (restricted: [0] = ρ + ρ_c,
        /// [1] null); valid until the next XC call on this object.
        const cufftDoubleComplex* density[2];
        /// V_xc(G) [Ha] of that input (spin: ½(V↑ + V↓)), the potential the
        /// core force and core strain term contract.
        const cufftDoubleComplex* potential;
    };

    /// @brief XC of a final orbital density for NLCC derivatives. Overwrites
    ///        this object's XC outputs; the SCF densities are untouched.
    ///        Stream-ordered, no sync.
    /// @param up Orbital density ρ(G) (restricted) or ρ↑(G), ng0 entries.
    /// @param down ρ↓(G) on the spin path, null when restricted.
    /// @return Augmented densities and the potential on the device.
    /// @throws std::invalid_argument without a core density or for a spin
    ///         shape that does not match this object.
    CoreXc core_exchange_correlation(const cufftDoubleComplex* up, const cufftDoubleComplex* down);

    /// @brief Whether a nonlinear core correction is loaded.
    /// @return true when the constructor received a core density.
    [[nodiscard]] bool has_core() const { return d_core_G_ != nullptr; }

    /// @brief V_eff(G) = V_loc + V_H + V_xc, then the UNNORMALIZED c2r to
    ///        V_eff(r) [Hartree]. Mirrors `VeffBuilder::step`.
    void assemble_veff();
    /// @brief Add a self-consistent dispersion potential to V_eff.
    /// @param term Term that outlives the SCF; null removes it.
    void set_dispersion(TsDispersion* term) { ts_ = term; }
    /// @brief Self-consistent dispersion term, null without one.
    /// @return The term given to `set_dispersion`.
    [[nodiscard]] TsDispersion* dispersion() const { return ts_; }
    /// @brief Refresh the dispersion potential from the current density.
    void update_ts();

    /// @brief Collinear: V_eff_σ from V_loc + V_H + V_xc_σ, then V_eff(r).
    /// @param spin 0 = α, 1 = β.
    void assemble_veff_spin(int spin);

    /// @brief Zero the real-space density accumulator the band solver fills.
    ///        Mirrors `DensityBuilder::begin`.
    void zero_accumulator();

    /// @brief ρ_old ← ρ (device-to-device), then ρ_acc(r) --r2c--> ρ(G)
    ///        scaled by 1/nr. Mirrors the first half of
    ///        `DensityBuilder::finish`. Restricted path only.
    void collect();

    /// @brief Collinear: r2c ρ_acc → ρ_out_σ(G) into a scratch slot for spin
    ///        `spin` (does not overwrite mixed ρ_σ yet). Call `mix_spin`
    ///        after both channels are collected.
    void collect_spin_out(int spin);

    /// @brief Joint alpha/beta Pulay mixing using the shared restricted engine.
    /// Histories contain concatenated spin channels. Convergence uses the joint
    /// UNMIXED output-input norm, independent of damping and Pulay weights;
    /// equal-opposite spin updates cannot cancel the stopping test.
    /// @param iter Zero-based SCF iteration; selects the history ring slot.
    void mix_spin(int iter, const int* step = nullptr);

    /// @brief Collinear: ρ_total(G) = ρ_↑(G) + ρ_↓(G) into d_rho_G_ for
    ///        Poisson / energy. Call at the top of every SCF iteration.
    void sync_total_rho();

    /// @brief Pulay/DIIS density mixing on the G-sphere.
    ///
    /// Pushes F = ρ − ρ_old and ρ_old onto a circular history of
    /// `pulay_depth` slots (same sliding-window ordering as the CPU's
    /// front-trimmed vector), builds B_ij = Re⟨F_i|F_j⟩ with one
    /// `cublasZgemm`, solves the scaled bordered system on device, and
    /// recombines ρ = Σ_i c_i(ρ_in^i + β F^i). Falls back to
    /// ρ = ρ_old + β F when the history holds fewer than 2 entries, exactly
    /// like the CPU.
    ///
    /// @param iter Zero-based SCF iteration index (selects the ring slot).
    void mix(int iter, const int* step = nullptr);
    const double* reduce_device(double vol_bohr, bool input_energy = false);
    const double* reduce_spin_device(double vol_bohr);

    /// @brief Device reductions producing every per-iteration scalar.
    ///
    /// @param vol_bohr Cell volume Ω [Bohr³].
    /// @param input_energy After collect() and before mix(), use the input
    ///        density for energy and the unmixed output for the residual.
    ///        Otherwise evaluate energy on the current density.
    /// @return Energy terms [Hartree] and the density-change L2 norm.
    IterationScalars reduce(double vol_bohr, bool input_energy = false);

    /// @brief Collinear energy + residual reductions.
    ///
    /// Hartree / local from total ρ; e_xc_int is the real-space spin integral
    /// (`e_xc_int_spin`); residual is the joint unmixed spin norm cached by
    /// `mix_spin`, independent of the chosen mixing fraction.
    /// @param vol_bohr Cell volume Ω [Bohr³].
    IterationScalars reduce_spin(double vol_bohr);

    /// @brief True when this object was constructed for collinear UKS.
    [[nodiscard]] bool spin_polarized() const { return spin_; }
    [[nodiscard]] SpinDensityDeviceView spin_density_device_view() const
    {
        if (!spin_)
            throw std::logic_error("spin density view requested from RKS");
        return {{d_rho_spin_G_[0], d_rho_spin_G_[1]}, ng0_, stream_};
    }

    /// @brief Real-space density accumulator ρ_acc(r), nr doubles (device).
    ///        The band solver writes here; it never frees the buffer.
    double* density_accumulator() { return d_rho_r_acc_; }

    /// @brief Real-space effective potential V_eff(r), nr doubles (device).
    ///        The band solver reads here; it never frees the buffer.
    [[nodiscard]] const double* effective_potential() const { return d_V_eff_r_; }

    /// @brief Mixed density ρ(G) on the density sphere (device), ng0 entries.
    ///        Used by analytic ionic forces after SCF; never freed by the
    ///        caller. Valid after the last `mix()` of a completed run.
    [[nodiscard]] const cufftDoubleComplex* device_rho_G() const { return d_rho_G_; }

    /// @brief Density-sphere G-count (`prob.gv0.count()`).
    [[nodiscard]] int n_g0() const { return ng0_; }

    /// @brief Real-space FFT grid point count (`ws.nr`).
    [[nodiscard]] int nr() const { return nr_; }

    /// @brief Cell volume Ω [Bohr³] used by the density side.
    [[nodiscard]] double omega() const { return omega_; }

    /// @brief Diagnostic readback of one G-sphere array (device-to-host).
    ///        Never called inside the SCF loop — tests and diagnostics only.
    /// @param which Field selector.
    /// @param out   Host buffer of `prob.gv0.count()` complex doubles.
    void fetch_g(GField which, std::complex<double>* out) const;

    /// @brief Diagnostic readback of V_eff(r) (device-to-host).
    ///        Never called inside the SCF loop — tests and diagnostics only.
    /// @param out Host buffer of `ws.nr` doubles [Hartree].
    void fetch_veff_r(double* out) const;

    /// @brief Real-space density ρ(r) [Bohr⁻³] via unnormalized c2r of ρ(G).
    ///
    /// Used by Nielsen–Martin cell stress after the reference SCF. Mutates
    /// staging buffers (`d_half_`, `d_rho_r_in_`); not on the SCF hot path.
    ///
    /// @param out Host buffer of `nr()` doubles.
    void fetch_rho_r(double* out);

    /// @brief Overwrite ρ(G) from a real-space density, scaled by `scale`.
    ///
    /// Frozen reference ρ'(r) = ρ₀(r)·scale with identical FFT shape, then r2c /
    /// gather with 1/nr. When `nr0 != nr()` falls back to a uniform mean
    /// density (rare under small strain at fixed ecut).
    ///
    /// @param rho_r0 Host real-space density [Bohr⁻³], length `nr0`.
    /// @param nr0    Length of `rho_r0`.
    /// @param scale  Volume remap Ω₀/Ω (dimensionless).
    void load_rho_r_scaled(const double* rho_r0, int nr0, double scale);

    /// @brief Real-space collinear spin density ρ_σ(r) via c2r of ρ_σ(G).
    ///
    /// Used by Nielsen–Martin spin stress after the reference SCF. Mutates
    /// staging buffers; not on the SCF hot path.
    ///
    /// @param spin 0 = α, 1 = β.
    /// @param out  Host buffer of `nr()` doubles [Bohr⁻³].
    /// @throws std::invalid_argument if not a spin density object.
    void fetch_rho_spin_r(int spin, double* out);

    /// @brief Overwrite both spin ρ_σ(G) and total ρ from real-space densities.
    ///
    /// Frozen spin densities on the identical reference FFT shape, then
    /// r2c / gather, then ρ_total = ρ_↑ + ρ_↓.
    ///
    /// @param rho_a0 Host ρ_↑ [Bohr⁻³], length `nr0`.
    /// @param rho_b0 Host ρ_↓ [Bohr⁻³], length `nr0`.
    /// @param nr0    Length of each host buffer.
    /// @param scale  Volume remap Ω₀/Ω (dimensionless).
    /// @throws std::invalid_argument if not a spin density object.
    void load_rho_spin_r_scaled(const double* rho_a0, const double* rho_b0, int nr0, double scale);

    /// @brief Non-default CUDA stream every density stage executes on.
    ///
    /// Never null after a successful constructor. Pass to
    /// `DeviceBandSolver` so the band side shares the same serial chain.
    /// @return Owned stream handle (destroyed in the destructor).
    [[nodiscard]] cudaStream_t stream() const { return stream_; }

  private:
    void free_all();

    TsDispersion* ts_ = nullptr;
    /// @brief XC input of one channel: @p valence itself, or valence plus
    ///        the core weight (1 restricted, ½ per spin channel) packed
    ///        into the channel's core scratch.
    const cufftDoubleComplex* xc_input(const cufftDoubleComplex* valence, int channel);
    void restricted_xc(const cufftDoubleComplex* valence);
    void spin_xc(const cufftDoubleComplex* up, const cufftDoubleComplex* down);
    /// @brief Real-space Cartesian gradients of one density.
    /// @param density ρ(G) on the density sphere (ng0 entries).
    /// @param fields Three contiguous nr planes ∂ρ/∂x, ∂ρ/∂y, ∂ρ/∂z
    ///        (one batched c2r transform).
    void gradients(const cufftDoubleComplex* density, double* fields);
    /// @brief GGA potential on the sphere, V(G) = [F(v_ρ) − i G·F(flux)]/N.
    /// @param fields Four nr planes: the three flux components, then the
    ///        local v_ρ; one batched r2c transform consumes them.
    /// @param potential Output V_xc(G) on the density sphere (ng0 entries).
    void project_gga(double* fields, cufftDoubleComplex* potential);
    void prepare_spin_mix();
    void mix_density(int iter, cufftDoubleComplex* output, const cufftDoubleComplex* input, int count, const int* step);

    int ng0_ = 0, nr_ = 0, nc_ = 0;
    int depth_ = 0;
    double mix_beta_ = 0;
    double omega_ = 0;
    cpu::xc::XCType xc_ = cpu::xc::XCType::LSDA;
    bool gga_ = false;
    bool spin_ = false;
    cudaStream_t stream_ = nullptr; ///< Non-default, borrowed or owned.
    bool owns_stream_ = false;
    FFTPlan3D fft_;    ///< Base density/band grid, never resized by XC.
    FFTPlan3D xc_fft_; ///< CPU-matched private padded XC quadrature.
    cublasHandle_t blas_ = nullptr;
    unsigned char* d_blas_work_ = nullptr;

    // Density-sphere arrays (ng0_)
    int* d_h_ = nullptr;
    int* d_k_ = nullptr;
    int* d_l_ = nullptr;
    double* d_g2_ = nullptr;
    cufftDoubleComplex* d_rho_G_ = nullptr;
    cufftDoubleComplex* d_rho_G_old_ = nullptr;
    cufftDoubleComplex* d_V_H_G_ = nullptr;
    cufftDoubleComplex* d_V_xc_G_ = nullptr;
    cufftDoubleComplex* d_V_loc_G_ = nullptr;
    cufftDoubleComplex* d_V_eff_G_ = nullptr;
    // NLCC (allocated only with a core density): ρ_c(G) and the augmented
    // XC input per channel.
    cufftDoubleComplex* d_core_G_ = nullptr;
    cufftDoubleComplex* d_xc_input_G_ = nullptr;

    // Collinear spin channels (allocated only when spin_ == true).
    cufftDoubleComplex* d_rho_spin_G_[2] = {nullptr, nullptr};
    cufftDoubleComplex* d_rho_spin_G_old_[2] = {nullptr, nullptr};
    cufftDoubleComplex* d_rho_spin_out_G_[2] = {nullptr, nullptr};
    cufftDoubleComplex* d_V_xc_spin_G_[2] = {nullptr, nullptr};
    double* d_rho_spin_r_[2] = {nullptr, nullptr};
    double* d_V_xc_spin_r_[2] = {nullptr, nullptr};
    cufftDoubleComplex* d_spin_residual_ = nullptr; ///< 2*ng0_ deltas/output scratch.

    // Pulay history ring (depth_ × (spin_ ? 2 : 1) × ng0_) + Gram / coefficients
    cufftDoubleComplex* d_res_hist_ = nullptr;
    cufftDoubleComplex* d_rho_hist_ = nullptr;
    cufftDoubleComplex* d_gram_ = nullptr; ///< depth_ × depth_, column-major.
    double* d_bordered_ = nullptr;
    int* d_retained_ = nullptr;
    double* d_coeff_ = nullptr; ///< depth_ mixing coefficients.

    // Grids
    // The shared staging and XC-only real arrays are sized for xc_fft_.
    // Base-grid transforms reuse their prefixes; accumulator/Veff stay nr_.
    cufftDoubleComplex* d_half_ = nullptr;
    double* d_rho_r_in_ = nullptr;  ///< ρ(r) input to XC.
    double* d_rho_r_acc_ = nullptr; ///< band-solver accumulator.
    double* d_V_xc_r_ = nullptr;
    double* d_exc_r_ = nullptr;
    double* d_V_eff_r_ = nullptr;

    // GGA-only scratch (allocated only when is_gga(xc_); else null). Each
    // set holds four contiguous nr planes: three Cartesian gradients that the
    // point kernel overwrites with the fluxes, then the local v_ρ. Restricted
    // PBE-family XC uses the α (unsigned) set only; collinear spin-GGA also
    // allocates the β (dn) set.
    double* d_gx_ = nullptr;        ///< Cartesian G_x per sphere entry [1/Bohr].
    double* d_gy_ = nullptr;        ///< Cartesian G_y per sphere entry [1/Bohr].
    double* d_gz_ = nullptr;        ///< Cartesian G_z per sphere entry [1/Bohr].
    int* d_xc_offset_ = nullptr;    ///< Half-spectrum slot per sphere entry;
                                    ///< ~index marks a conjugated (h < 0) entry.
    cufftHandle gradient_plan_ = 0; ///< Batched c2r of three gradients.
    cufftHandle flux_plan_ = 0;     ///< Batched r2c of three fluxes and v_ρ.
    double* d_grad_r_ = nullptr;    ///< Four nr planes, α or unsigned density.
    double* d_grad_dn_r_ = nullptr; ///< Four nr planes, β density (spin GGA).

    // Reduction scratch and outputs
    double* d_partials_ = nullptr;               ///< 4 × kReduceBlocks stage-1 partials.
    double* d_xc_partials_ = nullptr;            ///< kXcEnergyPartials for xc_energy.
    cufftDoubleComplex* d_spin_input_ = nullptr; ///< Packed immutable spin input.
    double* d_scalars_ = nullptr;                ///< 5 doubles: E_xc, e_h, e_xc_int,
                                                 ///< e_loc, resid.
};

} // namespace ATV::cuda::pw::internal
