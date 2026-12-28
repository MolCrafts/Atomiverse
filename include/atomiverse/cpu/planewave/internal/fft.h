/// @file cpu/planewave/internal/fft.h
/// @brief RAII wrappers around 3D transforms (full and pruned).
#pragma once

#include "atomiverse/core/precision.h"
#include <array>
#include <cstddef>
#include <fftw3.h>
#include <memory>
#include <new>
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
    fftw_plan fwd_ = nullptr;    // r2c: real → complex (Hermitian)
    fftw_plan bwd_ = nullptr;    // c2r: complex (Hermitian) → real
    fftw_plan fwd_cc_ = nullptr; // c2c forward: complex → complex
    fftw_plan bwd_cc_ = nullptr; // c2c backward: complex → complex
    int nx_, ny_, nz_;
    int nr_, nc_; // real size, complex (half) size
    AccReal* rbuf_ = nullptr;
    fftw_complex* cbuf_ = nullptr;

  public:
    /// @brief Plan the transforms (FFTW_ESTIMATE, threads sized by grid).
    /// @param nx Fastest-varying grid extent (points).
    /// @param ny Middle grid extent (points).
    /// @param nz Slowest-varying grid extent (points).
    FFTPlan3D(int nx, int ny, int nz);
    ~FFTPlan3D();
    FFTPlan3D(const FFTPlan3D&) = delete;
    FFTPlan3D& operator=(const FFTPlan3D&) = delete;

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
/// Plans use FFTW_ESTIMATE and are created and destroyed under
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

    /// @brief Plan the pruned transforms.
    /// @param layout complex (in-place c2c) or half_complex (r2c/c2r).
    /// @param nx Fastest grid extent (points).
    /// @param ny Middle grid extent (points).
    /// @param nz Slowest grid extent (points).
    /// @param active_x Leading x columns (complex: of nx; half_complex: of
    ///        nx/2+1) that hold modes.
    /// @param active_y Leading y rows that hold modes.
    /// @param mirrored_y Whether rows [ny − active_y, ny) also hold modes.
    PrunedFFT3D(Layout layout, int nx, int ny, int nz, int active_x, int active_y, bool mirrored_y);

    /// @brief Unnormalized in-place forward c2c (complex layout).
    /// @param grid nr() complex points, `fftw_malloc`-aligned.
    void forward(fftw_complex* grid) const;
    /// @brief Unnormalized in-place backward c2c (complex layout).
    /// @param grid nr() complex points, zero outside the active sticks,
    ///        `fftw_malloc`-aligned.
    void backward(fftw_complex* grid) const;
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
    std::array<FftPlan, 3> forward_, backward_; // x, y, z passes
};

/// @brief RAII `fftw_malloc` buffer (SIMD-aligned), for pre-allocated
///        step-helper scratch. `resize()` is idempotent for equal sizes,
///        so `prepare()` can be re-invoked across geometry changes without
///        reallocating when the grid is unchanged.
/// @tparam T Element type (`AccReal` or `fftw_complex`).
template <typename T>
class FftBuffer
{
    T* p_ = nullptr;
    std::size_t n_ = 0;

  public:
    FftBuffer() = default;
    explicit FftBuffer(std::size_t n) { resize(n); }
    ~FftBuffer()
    {
        if (p_)
            fftw_free(p_);
    }
    FftBuffer(const FftBuffer&) = delete;
    FftBuffer& operator=(const FftBuffer&) = delete;
    FftBuffer(FftBuffer&& o) noexcept : p_(o.p_), n_(o.n_)
    {
        o.p_ = nullptr;
        o.n_ = 0;
    }
    FftBuffer& operator=(FftBuffer&& o) noexcept
    {
        if (this != &o)
        {
            if (p_)
                fftw_free(p_);
            p_ = o.p_;
            n_ = o.n_;
            o.p_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }

    /// @brief Ensure capacity for `n` elements (no-op when unchanged).
    void resize(std::size_t n)
    {
        if (n == n_)
            return;
        if (p_)
            fftw_free(p_);
        p_ = static_cast<T*>(fftw_malloc(sizeof(T) * n));
        if (!p_)
            throw std::bad_alloc();
        n_ = n;
    }
    T* data() { return p_; }
    [[nodiscard]] const T* data() const { return p_; }
    [[nodiscard]] std::size_t size() const { return n_; }
};

} // namespace ATV::cpu::pw::internal
