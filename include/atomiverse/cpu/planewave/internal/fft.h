/// @file cpu/planewave/internal/fft.h
/// @brief RAII wrapper around FFTW3 3D transforms.
#pragma once

#include "atomiverse/core/precision.h"
#include <cstddef>
#include <fftw3.h>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {

/// @brief Deleter that destroys an FFTW plan under the shared planner mutex.
struct DestroyFFTWPlan {
    /// @brief Destroy @p plan (FFTW's planner is not thread-safe).
    /// @param plan Plan to destroy; null is ignored.
    void operator()(fftw_plan plan) const;
};
/// @brief Owning FFTW plan handle.
using FFTWPlan =
    std::unique_ptr<std::remove_pointer_t<fftw_plan>, DestroyFFTWPlan>;

/// @brief One 3D FFTW plan set (r2c, c2r, in-place c2c) for an nx·ny·nz grid.
///
/// Plans are created and destroyed under `device::fftw_planner_mutex()`.
/// Executions use FFTW's new-array interface on caller arrays: an array that
/// is not `fftw_malloc`-aligned is staged through the plan's own buffers for
/// r2c/c2r, and rejected for c2c (which has no staging buffer).
class FFTPlan3D {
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
    /// @param scratch Half-complex spectrum of nc() entries; overwritten
    ///        (FFTW c2r destroys its input). A misaligned array is first
    ///        staged into the plan's own buffer and is then left intact.
    /// @param out Real grid of nr() samples.
    void c2r_consume(fftw_complex* scratch, AccReal* out);
    /// @brief Unnormalized in-place forward complex transform.
    /// @param inout Full complex grid of nr() entries, `fftw_malloc`-aligned
    ///        (e.g. an FFTWBuffer); throws std::invalid_argument otherwise.
    void c2c_fwd(fftw_complex* inout);
    /// @brief Unnormalized in-place backward complex transform.
    /// @param inout Full complex grid of nr() entries, `fftw_malloc`-aligned
    ///        (e.g. an FFTWBuffer); throws std::invalid_argument otherwise.
    void c2c_bwd(fftw_complex* inout);
    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    int nr() const { return nr_; }
    int nc() const { return nc_; }
};

/// @brief RAII `fftw_malloc` buffer (SIMD-aligned), for pre-allocated
///        step-helper scratch. `resize()` is idempotent for equal sizes,
///        so `prepare()` can be re-invoked across geometry changes without
///        reallocating when the grid is unchanged.
/// @tparam T Element type (`AccReal` or `fftw_complex`).
template <typename T>
class FFTWBuffer {
    T* p_ = nullptr;
    std::size_t n_ = 0;

  public:
    FFTWBuffer() = default;
    explicit FFTWBuffer(std::size_t n) { resize(n); }
    ~FFTWBuffer() {
        if (p_)
            fftw_free(p_);
    }
    FFTWBuffer(const FFTWBuffer&) = delete;
    FFTWBuffer& operator=(const FFTWBuffer&) = delete;
    FFTWBuffer(FFTWBuffer&& o) noexcept : p_(o.p_), n_(o.n_) {
        o.p_ = nullptr;
        o.n_ = 0;
    }
    FFTWBuffer& operator=(FFTWBuffer&& o) noexcept {
        if (this != &o) {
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
    void resize(std::size_t n) {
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
    const T* data() const { return p_; }
    std::size_t size() const { return n_; }
};

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
