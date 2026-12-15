/// @file cpu/planewave/internal/fft.cpp
/// @brief FFTW3 wrapper implementation.

#include "atomiverse/cpu/planewave/internal/fft.h"
#include "atomiverse/cpu/device/fftw_threads.h"
#include <cstring>
#include <mutex>

namespace ATV {
namespace cpu {
namespace pw {
namespace internal {
namespace {
// Every plan is created on fftw_malloc storage, so a new-array execution is
// valid only on arrays with that same (maximal) SIMD alignment.
bool plan_aligned(const void* data) {
    return fftw_alignment_of(static_cast<double*>(const_cast<void*>(data)))
           == 0;
}
} // namespace

void DestroyFFTWPlan::operator()(fftw_plan plan) const {
    if (!plan)
        return;
    std::lock_guard lock(device::fftw_planner_mutex());
    fftw_destroy_plan(plan);
}

FFTPlan3D::FFTPlan3D(int nx, int ny, int nz, ComplexPlanning planning)
    : nx_(nx), ny_(ny), nz_(nz) {
    nr_ = nx * ny * nz;
    nc_ = (nx / 2 + 1) * ny * nz;
    FFTWBuffer<fftw_complex> planning_grid(static_cast<size_t>(nr_));
    rbuf_ = fftw_alloc_real(static_cast<size_t>(nr_));
    cbuf_ = fftw_alloc_complex(static_cast<size_t>(nc_));
    if (!rbuf_ || !cbuf_) {
        if (rbuf_)
            fftw_free(rbuf_);
        if (cbuf_)
            fftw_free(cbuf_);
        throw std::runtime_error("FFTPlan3D: allocation failed");
    }
    std::lock_guard lock(device::fftw_planner_mutex());
    device::ensure_fftw_threads(nr_);
    fwd_ = fftw_plan_dft_r2c_3d(nz, ny, nx, rbuf_, cbuf_,
                                FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
    bwd_ = fftw_plan_dft_c2r_3d(nz, ny, nx, cbuf_, rbuf_, FFTW_ESTIMATE);
    auto* grid = planning_grid.data();
    fwd_cc_ =
        fftw_plan_dft_3d(nz, ny, nx, grid, grid, FFTW_FORWARD, FFTW_ESTIMATE);
    bwd_cc_ =
        fftw_plan_dft_3d(nz, ny, nx, grid, grid, FFTW_BACKWARD, FFTW_ESTIMATE);
}

FFTPlan3D::~FFTPlan3D() {
    std::lock_guard lock(device::fftw_planner_mutex());
    if (fwd_)
        fftw_destroy_plan(fwd_);
    if (bwd_)
        fftw_destroy_plan(bwd_);
    if (fwd_cc_)
        fftw_destroy_plan(fwd_cc_);
    if (bwd_cc_)
        fftw_destroy_plan(bwd_cc_);
    if (rbuf_)
        fftw_free(rbuf_);
    if (cbuf_)
        fftw_free(cbuf_);
}

void FFTPlan3D::r2c(const AccReal* in, fftw_complex* out) {
    // FFTW_PRESERVE_INPUT: an aligned caller array is read in place.
    auto* input = const_cast<AccReal*>(in);
    if (!plan_aligned(input)) {
        std::memcpy(rbuf_, in, static_cast<size_t>(nr_) * sizeof(AccReal));
        input = rbuf_;
    }
    if (plan_aligned(out)) {
        fftw_execute_dft_r2c(fwd_, input, out);
    } else {
        fftw_execute_dft_r2c(fwd_, input, cbuf_);
        std::memcpy(out, cbuf_,
                    static_cast<size_t>(nc_) * sizeof(fftw_complex));
    }
}

void FFTPlan3D::c2r(const fftw_complex* in, AccReal* out) {
    std::memcpy(cbuf_, in, static_cast<size_t>(nc_) * sizeof(fftw_complex));
    c2r_consume(cbuf_, out);
}

void FFTPlan3D::c2r_consume(fftw_complex* scratch, AccReal* out) {
    if (!plan_aligned(scratch)) {
        if (scratch != cbuf_)
            std::memcpy(cbuf_, scratch,
                        static_cast<size_t>(nc_) * sizeof(fftw_complex));
        scratch = cbuf_;
    }
    if (plan_aligned(out)) {
        fftw_execute_dft_c2r(bwd_, scratch, out);
    } else {
        fftw_execute_dft_c2r(bwd_, scratch, rbuf_);
        std::memcpy(out, rbuf_, static_cast<size_t>(nr_) * sizeof(AccReal));
    }
}

void FFTPlan3D::c2c_fwd(fftw_complex* inout) {
    if (!plan_aligned(inout))
        throw std::invalid_argument(
            "FFTPlan3D::c2c_fwd: grid must be fftw_malloc-aligned");
    fftw_execute_dft(fwd_cc_, inout, inout);
}

void FFTPlan3D::c2c_bwd(fftw_complex* inout) {
    if (!plan_aligned(inout))
        throw std::invalid_argument(
            "FFTPlan3D::c2c_bwd: grid must be fftw_malloc-aligned");
    fftw_execute_dft(bwd_cc_, inout, inout);
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
