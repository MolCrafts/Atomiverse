/// @file cpu/planewave/internal/fft.h
/// @brief RAII wrappers around 3D transforms (full and pruned).
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/device/fft_buffer.h"
#include <array>
#include <cstddef>
#include <cstdlib>
#include <fftw3.h>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace ATV::cpu::pw::internal
{

/// @brief Deleter that destroys a plan under the shared planner mutex.
struct DestroyFftPlan
{
    /// @brief Destroy @p plan (the planner is not thread-safe).
    /// @param plan Plan to destroy; null is ignored.
    void operator()(fftw_plan plan) const;
};
/// @brief Owning plan handle.
using FftPlan = std::unique_ptr<std::remove_pointer_t<fftw_plan>, DestroyFftPlan>;

/// @brief One 3D plan set (r2c, c2r, in-place c2c) for an nx·ny·nz grid.
///
/// Plans are created and destroyed under `device::fft_planner_mutex()`.
/// Executions use the new-array interface on caller arrays: an array without
/// SIMD alignment is staged through the plan's own buffers for r2c/c2r, and
/// rejected for c2c (which has no staging buffer).
class FFTPlan3D
{
    int nx_, ny_, nz_;
    int nr_, nc_; // real size, complex (half) size
    device::FftBuffer<AccReal> rbuf_;
    device::FftBuffer<fftw_complex> cbuf_;
    FftPlan fwd_;    // r2c: real → complex (Hermitian)
    FftPlan bwd_;    // c2r: complex (Hermitian) → real
    FftPlan fwd_cc_; // c2c forward: complex → complex
    FftPlan bwd_cc_; // c2c backward: complex → complex

  public:
    /// @brief Plan the transforms (FFTW_ESTIMATE, threads sized by grid).
    /// @param nx Fastest-varying grid extent (points).
    /// @param ny Middle grid extent (points).
    /// @param nz Slowest-varying grid extent (points).
    FFTPlan3D(int nx, int ny, int nz);

    /// @brief Unnormalized forward real→half-complex transform.
    /// @param in Real grid of nr() samples; preserved.
    /// @param out Half-complex spectrum of nc() entries.
    void r2c(const AccReal* in, fftw_complex* out);
    /// @brief Unnormalized backward half-complex→real transform.
    /// @param in Half-complex spectrum of nc() entries; preserved.
    /// @param out Real grid of nr() samples.
    void c2r(const fftw_complex* in, AccReal* out);
    /// @brief c2r() without the defensive input copy.
    /// @param scratch Half-complex spectrum of nc() entries; overwritten (c2r
    ///        destroys its input). A misaligned array is first staged into the
    ///        plan's own buffer and is then left intact.
    /// @param out Real grid of nr() samples.
    void c2r_consume(fftw_complex* scratch, AccReal* out);
    /// @brief Unnormalized in-place forward complex transform.
    /// @param inout Full complex grid of nr() entries, `fftw_malloc`-aligned
    ///        (e.g. an FftBuffer); throws std::invalid_argument otherwise.
    void c2c_fwd(fftw_complex* inout);
    /// @brief Unnormalized in-place backward complex transform.
    /// @param inout Full complex grid of nr() entries, `fftw_malloc`-aligned
    ///        (e.g. an FftBuffer); throws std::invalid_argument otherwise.
    void c2c_bwd(fftw_complex* inout);
    [[nodiscard]] int nx() const { return nx_; }
    [[nodiscard]] int ny() const { return ny_; }
    [[nodiscard]] int nz() const { return nz_; }
    [[nodiscard]] int nr() const { return nr_; }
    [[nodiscard]] int nc() const { return nc_; }
};

/// @brief Storage index of a signed Fourier mode on an n-point FFT axis.
/// @param mode Miller index (any sign).
/// @param n Axis length (points), positive.
/// @return The FFT array index in [0, n).
inline int fft_index(int mode, int n) { return (mode % n + n) % n; }

/// @brief Whether a Fourier mode lies strictly below Nyquist on every axis.
/// A truncated band mesh must not fold high augmentation modes onto orbital products.
inline bool below_nyquist(int h, int k, int l, int nx, int ny, int nz)
{
    return std::abs(h) < (nx + 1) / 2 && std::abs(k) < (ny + 1) / 2 && std::abs(l) < (nz + 1) / 2;
}

/// @brief Half-complex (r2c) storage index of a signed Fourier mode.
///
/// A mode in the upper x half is stored as its Hermitian partner −G; read
/// (or write) the conjugate there.
/// @param h Miller index along x.
/// @param k Miller index along y.
/// @param l Miller index along z.
/// @param nx Grid extent along x (points).
/// @param ny Grid extent along y (points).
/// @param nz Grid extent along z (points).
/// @param conj Set to whether the stored value is the conjugate.
/// @return Flat index in [0, (nx/2+1)·ny·nz).
inline int half_complex_index(int h, int k, int l, int nx, int ny, int nz, bool& conj)
{
    int x = fft_index(h, nx);
    int y = fft_index(k, ny);
    int z = fft_index(l, nz);
    conj = x > nx / 2;
    if (conj)
    {
        x = nx - x;
        y = (ny - y) % ny;
        z = (nz - z) % nz;
    }
    return x + (nx / 2 + 1) * (y + ny * z);
}

/// @brief 3D FFT that runs the y and z passes only where modes can live.
///
/// x-fastest layout. The x pass transforms every row; after it no later pass
/// mixes different x columns, so the y pass runs on the first `active_x`
/// columns only, and the z pass on the sticks of those columns whose y index
/// lies in [0, active_y) (and, when `mirrored_y`, also in
/// [ny − active_y, ny), the negative-k image). Every forward output and
/// backward input outside those sticks is unspecified, so callers read and
/// write only modes inside them (and zero the input before a backward pass).
/// A mirrored window that would overlap itself falls back to all y rows.
/// Plans are created and destroyed under
/// `device::fft_planner_mutex()` with threads sized by the grid.
class PrunedFFT3D
{
  public:
    /// @brief Storage of the transformed grid.
    enum class Layout
    {
        complex,     ///< In-place c2c on nx·ny·nz complex points.
        half_complex ///< r2c/c2r with (nx/2+1)·ny·nz complex modes.
    };

    /// @brief Planner effort on the private scratch arrays.
    enum class Planning : unsigned
    {
        estimate = FFTW_ESTIMATE,
        measure = FFTW_MEASURE
    };

    /// @brief Plan the pruned transforms.
    /// @param layout complex (in-place c2c) or half_complex (r2c/c2r).
    /// @param nx Fastest grid extent (points).
    /// @param ny Middle grid extent (points).
    /// @param nz Slowest grid extent (points).
    /// @param active_x Leading x columns (complex: of nx; half_complex: of
    ///        nx/2+1) that hold modes.
    /// @param active_y Leading y rows that hold modes.
    /// @param mirrored_y Whether rows [ny − active_y, ny) also hold modes.
    /// @param planning Estimate costs or time the candidate transforms during setup.
    PrunedFFT3D(Layout layout, int nx, int ny, int nz, int active_x, int active_y, bool mirrored_y,
                Planning planning = Planning::estimate);

    /// @brief Unnormalized in-place forward c2c (complex layout).
    /// @param grid nr() complex points, `fftw_malloc`-aligned.
    void forward(fftw_complex* grid) const;
    /// @brief Unnormalized in-place backward c2c (complex layout).
    /// @param grid nr() complex points, zero outside the active sticks,
    ///        `fftw_malloc`-aligned.
    void backward(fftw_complex* grid) const;
    /// @brief Apply F diag(field) F† without normalization, on the active complex sticks.
    /// @param grid Aligned complex grid, initially zero outside the active sticks.
    /// @param field Real multiplier in x-fastest order, nr() entries.
    void apply_real(fftw_complex* grid, const AccReal* field) const;
    /// @brief Unnormalized forward r2c (half_complex layout).
    /// @param field nr() real samples, `fftw_malloc`-aligned; preserved.
    /// @param modes nc() modes, `fftw_malloc`-aligned.
    void r2c(const AccReal* field, fftw_complex* modes) const;
    /// @brief Unnormalized backward c2r (half_complex layout).
    /// @param modes nc() modes, zero outside the active sticks; overwritten.
    /// @param field nr() real samples, `fftw_malloc`-aligned.
    void c2r_consume(fftw_complex* modes, AccReal* field) const;

    /// @return Grid extent along x (points).
    [[nodiscard]] int nx() const { return nx_; }
    /// @return Grid extent along y (points).
    [[nodiscard]] int ny() const { return ny_; }
    /// @return Grid extent along z (points).
    [[nodiscard]] int nz() const { return nz_; }
    /// @return Real-space points nx·ny·nz.
    [[nodiscard]] int nr() const { return nx_ * ny_ * nz_; }
    /// @return Stored complex modes (nr() or (nx/2+1)·ny·nz).
    [[nodiscard]] int nc() const { return layout_ == Layout::complex ? nr() : (nx_ / 2 + 1) * ny_ * nz_; }

  private:
    Layout layout_;
    int nx_, ny_, nz_;
    void forward_xy_(fftw_complex* slab) const;
    void backward_xy_(fftw_complex* slab) const;
    int slab_size_;                             // Points transformed together by the x and y passes.
    std::array<FftPlan, 3> forward_, backward_; // x, y, z passes
};

} // namespace ATV::cpu::pw::internal
