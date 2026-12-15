/// @file cpu/planewave/internal/fft.cpp
/// @brief FFTW3 wrapper implementation.

#include "atomiverse/cpu/planewave/internal/fft.h"
#include "atomiverse/cpu/device/fftw_threads.h"
#include <cstring>
#include <mutex>
#include <stdexcept>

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


PrunedFFT3D::PrunedFFT3D(Layout layout, int nx, int ny, int nz, int active_x,
                         int active_y, bool mirrored_y)
    : layout_(layout), nx_(nx), ny_(ny), nz_(nz) {
    const bool complex = layout == Layout::complex;
    const int pitch = complex ? nx : nx / 2 + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0 || active_x <= 0 || active_x > pitch
        || active_y <= 0 || active_y > ny)
        throw std::invalid_argument("PrunedFFT3D: invalid grid or window");
    if (mirrored_y && 2 * active_y >= ny) {
        active_y = ny; // the two windows would overlap: keep every row
        mirrored_y = false;
    }
    const int plane = pitch * ny;
    FFTWBuffer<AccReal> field(complex ? 0 : std::size_t(nr()));
    FFTWBuffer<fftw_complex> modes(std::size_t(nc()));
    auto* g = modes.data();
    auto* r = field.data();
    const fftw_iodim y{ny, pitch, pitch}, z{nz, plane, plane};
    const fftw_iodim rows[] = {{active_x, 1, 1}, {nz, plane, plane}};
    const int wrap = (ny - active_y) * pitch;
    const fftw_iodim sticks[] = {
        {active_x, 1, 1}, {active_y, pitch, pitch}, {2, wrap, wrap}};
    std::lock_guard lock(device::fftw_planner_mutex());
    device::ensure_fftw_threads(nr());
    for (int sign : {FFTW_FORWARD, FFTW_BACKWARD}) {
        auto& plans = sign == FFTW_FORWARD ? forward_ : backward_;
        if (complex)
            plans[0].reset(fftw_plan_many_dft(1, &nx_, ny * nz, g, nullptr, 1,
                                              nx, g, nullptr, 1, nx, sign,
                                              FFTW_ESTIMATE));
        else if (sign == FFTW_FORWARD)
            plans[0].reset(fftw_plan_many_dft_r2c(1, &nx_, ny * nz, r, nullptr,
                                                  1, nx, g, nullptr, 1, pitch,
                                                  FFTW_ESTIMATE));
        else
            plans[0].reset(fftw_plan_many_dft_c2r(1, &nx_, ny * nz, g, nullptr,
                                                  1, pitch, r, nullptr, 1, nx,
                                                  FFTW_ESTIMATE));
        plans[1].reset(
            fftw_plan_guru_dft(1, &y, 2, rows, g, g, sign, FFTW_ESTIMATE));
        plans[2].reset(fftw_plan_guru_dft(1, &z, mirrored_y ? 3 : 2, sticks, g,
                                          g, sign, FFTW_ESTIMATE));
        if (!plans[0] || !plans[1] || !plans[2])
            throw std::runtime_error("PrunedFFT3D: planning failed");
    }
}

void PrunedFFT3D::forward(fftw_complex* grid) const {
    if (layout_ != Layout::complex || !plan_aligned(grid))
        throw std::invalid_argument("PrunedFFT3D::forward: aligned complex "
                                    "grid required");
    for (const auto& pass : forward_)
        fftw_execute_dft(pass.get(), grid, grid);
}

void PrunedFFT3D::backward(fftw_complex* grid) const {
    if (layout_ != Layout::complex || !plan_aligned(grid))
        throw std::invalid_argument("PrunedFFT3D::backward: aligned complex "
                                    "grid required");
    for (int pass = 2; pass >= 0; --pass)
        fftw_execute_dft(backward_[pass].get(), grid, grid);
}

void PrunedFFT3D::r2c(const AccReal* field, fftw_complex* modes) const {
    if (layout_ != Layout::half_complex || !plan_aligned(field)
        || !plan_aligned(modes))
        throw std::invalid_argument("PrunedFFT3D::r2c: aligned half-complex "
                                    "arrays required");
    // A 1D out-of-place r2c batch preserves its input.
    fftw_execute_dft_r2c(forward_[0].get(), const_cast<AccReal*>(field),
                         modes);
    fftw_execute_dft(forward_[1].get(), modes, modes);
    fftw_execute_dft(forward_[2].get(), modes, modes);
}

void PrunedFFT3D::c2r_consume(fftw_complex* modes, AccReal* field) const {
    if (layout_ != Layout::half_complex || !plan_aligned(field)
        || !plan_aligned(modes))
        throw std::invalid_argument("PrunedFFT3D::c2r_consume: aligned "
                                    "half-complex arrays required");
    fftw_execute_dft(backward_[2].get(), modes, modes);
    fftw_execute_dft(backward_[1].get(), modes, modes);
    fftw_execute_dft_c2r(backward_[0].get(), modes, field);
}

} // namespace internal
} // namespace pw
} // namespace cpu
} // namespace ATV
