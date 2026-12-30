/// @file cpu/planewave/internal/fft.cpp
/// @brief FFT wrapper implementation.

#include "atomiverse/cpu/planewave/internal/fft.h"
#include "atomiverse/cpu/device/fft_threads.h"
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace ATV::cpu::pw::internal
{
namespace
{
// Every plan is created on fftw_malloc storage, so a new-array execution is
// valid only on arrays with that same (maximal) SIMD alignment.
bool plan_aligned(const void* data) { return fftw_alignment_of(static_cast<double*>(const_cast<void*>(data))) == 0; }
} // namespace

void DestroyFftPlan::operator()(fftw_plan plan) const
{
    if (!plan)
        return;
    std::scoped_lock lock(device::fft_planner_mutex());
    fftw_destroy_plan(plan);
}

FFTPlan3D::FFTPlan3D(int nx, int ny, int nz)
    : nx_(nx), ny_(ny), nz_(nz), nr_(nx * ny * nz), nc_((nx / 2 + 1) * ny * nz), rbuf_(static_cast<size_t>(nr_)),
      cbuf_(static_cast<size_t>(nc_))
{
    device::FftBuffer<fftw_complex> planning_grid(static_cast<size_t>(nr_));
    std::scoped_lock lock(device::fft_planner_mutex());
    device::ensure_fft_threads(nr_);
    fwd_.reset(fftw_plan_dft_r2c_3d(nz, ny, nx, rbuf_.data(), cbuf_.data(), FFTW_ESTIMATE | FFTW_PRESERVE_INPUT));
    bwd_.reset(fftw_plan_dft_c2r_3d(nz, ny, nx, cbuf_.data(), rbuf_.data(), FFTW_ESTIMATE));
    auto* grid = planning_grid.data();
    fwd_cc_.reset(fftw_plan_dft_3d(nz, ny, nx, grid, grid, FFTW_FORWARD, FFTW_ESTIMATE));
    bwd_cc_.reset(fftw_plan_dft_3d(nz, ny, nx, grid, grid, FFTW_BACKWARD, FFTW_ESTIMATE));
}

void FFTPlan3D::r2c(const AccReal* in, fftw_complex* out)
{
    // FFTW_PRESERVE_INPUT: an aligned caller array is read in place.
    auto* input = const_cast<AccReal*>(in);
    if (!plan_aligned(input))
    {
        std::memcpy(rbuf_.data(), in, static_cast<size_t>(nr_) * sizeof(AccReal));
        input = rbuf_.data();
    }
    if (plan_aligned(out))
    {
        fftw_execute_dft_r2c(fwd_.get(), input, out);
    }
    else
    {
        fftw_execute_dft_r2c(fwd_.get(), input, cbuf_.data());
        std::memcpy(out, cbuf_.data(), static_cast<size_t>(nc_) * sizeof(fftw_complex));
    }
}

void FFTPlan3D::c2r(const fftw_complex* in, AccReal* out)
{
    std::memcpy(cbuf_.data(), in, static_cast<size_t>(nc_) * sizeof(fftw_complex));
    c2r_consume(cbuf_.data(), out);
}

void FFTPlan3D::c2r_consume(fftw_complex* scratch, AccReal* out)
{
    if (!plan_aligned(scratch))
    {
        if (scratch != cbuf_.data())
            std::memcpy(cbuf_.data(), scratch, static_cast<size_t>(nc_) * sizeof(fftw_complex));
        scratch = cbuf_.data();
    }
    if (plan_aligned(out))
    {
        fftw_execute_dft_c2r(bwd_.get(), scratch, out);
    }
    else
    {
        fftw_execute_dft_c2r(bwd_.get(), scratch, rbuf_.data());
        std::memcpy(out, rbuf_.data(), static_cast<size_t>(nr_) * sizeof(AccReal));
    }
}

void FFTPlan3D::c2c_fwd(fftw_complex* inout)
{
    if (!plan_aligned(inout))
        throw std::invalid_argument("FFTPlan3D::c2c_fwd: grid must be fftw_malloc-aligned");
    fftw_execute_dft(fwd_cc_.get(), inout, inout);
}

void FFTPlan3D::c2c_bwd(fftw_complex* inout)
{
    if (!plan_aligned(inout))
        throw std::invalid_argument("FFTPlan3D::c2c_bwd: grid must be fftw_malloc-aligned");
    fftw_execute_dft(bwd_cc_.get(), inout, inout);
}

PrunedFFT3D::PrunedFFT3D(Layout layout, int nx, int ny, int nz, int active_x, int active_y, bool mirrored_y,
                         Planning planning)
    : layout_(layout), nx_(nx), ny_(ny), nz_(nz)
{
    const bool complex = layout == Layout::complex;
    const int pitch = complex ? nx : nx / 2 + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0 || active_x <= 0 || active_x > pitch || active_y <= 0 || active_y > ny)
        throw std::invalid_argument("PrunedFFT3D: invalid grid or window");
    if (mirrored_y && 2 * active_y >= ny)
    {
        active_y = ny; // the two windows would overlap: keep every row
        mirrored_y = false;
    }
    const int plane = pitch * ny;
    device::FftBuffer<AccReal> field{complex ? 0 : static_cast<std::size_t>(nr())};
    device::FftBuffer<fftw_complex> modes{static_cast<std::size_t>(nc())};
    auto* g = modes.data();
    auto* r = field.data();
    const fftw_iodim y{ny, pitch, pitch};
    const fftw_iodim z{nz, plane, plane};
    // Keep the whole batch for threaded plans and for planes that would
    // violate the new-array alignment contract. Only z mixes xy planes.
    const bool stream =
        complex && device::team_for(nr(), device::kFftPointsPerThread) == 1 && (nz == 1 || plan_aligned(g + plane));
    const int depth = stream ? 1 : nz;
    slab_size_ = plane * depth;
    const fftw_iodim rows[] = {{active_x, 1, 1}, {depth, plane, plane}};
    const int wrap = (ny - active_y) * pitch;
    const fftw_iodim sticks[] = {{active_x, 1, 1}, {active_y, pitch, pitch}, {2, wrap, wrap}};
    std::scoped_lock lock(device::fft_planner_mutex());
    device::ensure_fft_threads(nr());
    const auto flags = static_cast<unsigned>(planning);
    for (int sign : {FFTW_FORWARD, FFTW_BACKWARD})
    {
        auto& plans = sign == FFTW_FORWARD ? forward_ : backward_;
        if (complex)
        {
            plans[0].reset(fftw_plan_many_dft(1, &nx_, ny * depth, g, nullptr, 1, nx, g, nullptr, 1, nx, sign, flags));
        }
        else if (sign == FFTW_FORWARD)
        {
            plans[0].reset(fftw_plan_many_dft_r2c(1, &nx_, ny * nz, r, nullptr, 1, nx, g, nullptr, 1, pitch, flags));
        }
        else
        {
            plans[0].reset(fftw_plan_many_dft_c2r(1, &nx_, ny * nz, g, nullptr, 1, pitch, r, nullptr, 1, nx, flags));
        }
        plans[1].reset(fftw_plan_guru_dft(1, &y, 2, rows, g, g, sign, flags));
        plans[2].reset(fftw_plan_guru_dft(1, &z, mirrored_y ? 3 : 2, sticks, g, g, sign, flags));
        if (!plans[0] || !plans[1] || !plans[2])
            throw std::runtime_error("PrunedFFT3D: planning failed");
    }
}

void PrunedFFT3D::forward_xy_(fftw_complex* slab) const
{
    fftw_execute_dft(forward_[0].get(), slab, slab);
    fftw_execute_dft(forward_[1].get(), slab, slab);
}

void PrunedFFT3D::forward(fftw_complex* grid) const
{
    if (layout_ != Layout::complex || !plan_aligned(grid))
    {
        throw std::invalid_argument("PrunedFFT3D::forward: aligned complex "
                                    "grid required");
    }
    for (int i = 0; i < nr(); i += slab_size_)
        forward_xy_(grid + i);
    fftw_execute_dft(forward_[2].get(), grid, grid);
}

void PrunedFFT3D::backward_xy_(fftw_complex* slab) const
{
    fftw_execute_dft(backward_[1].get(), slab, slab);
    fftw_execute_dft(backward_[0].get(), slab, slab);
}

void PrunedFFT3D::backward(fftw_complex* grid) const
{
    if (layout_ != Layout::complex || !plan_aligned(grid))
    {
        throw std::invalid_argument("PrunedFFT3D::backward: aligned complex "
                                    "grid required");
    }
    fftw_execute_dft(backward_[2].get(), grid, grid);
    for (int i = 0; i < nr(); i += slab_size_)
        backward_xy_(grid + i);
}

void PrunedFFT3D::apply_real(fftw_complex* grid, const AccReal* field) const
{
    if (layout_ != Layout::complex || !plan_aligned(grid))
        throw std::invalid_argument("PrunedFFT3D::apply_real: aligned complex grid required");
    // Fz commutes with Fxy. Between the two z passes, finish each
    // Fxy diag(field_z) Fxy† in cache instead of streaming the full
    // volume five times. The transform count and normalization are unchanged.
    fftw_execute_dft(backward_[2].get(), grid, grid);
    for (int i = 0; i < nr(); i += slab_size_)
    {
        auto* slab = grid + i;
        backward_xy_(slab);
        for (int j = 0; j < slab_size_; ++j)
        {
            slab[j][0] *= field[i + j];
            slab[j][1] *= field[i + j];
        }
        forward_xy_(slab);
    }
    fftw_execute_dft(forward_[2].get(), grid, grid);
}

void PrunedFFT3D::r2c(const AccReal* field, fftw_complex* modes) const
{
    if (layout_ != Layout::half_complex || !plan_aligned(field) || !plan_aligned(modes))
    {
        throw std::invalid_argument("PrunedFFT3D::r2c: aligned half-complex "
                                    "arrays required");
    }
    // A 1D out-of-place r2c batch preserves its input.
    fftw_execute_dft_r2c(forward_[0].get(), const_cast<AccReal*>(field), modes);
    fftw_execute_dft(forward_[1].get(), modes, modes);
    fftw_execute_dft(forward_[2].get(), modes, modes);
}

void PrunedFFT3D::c2r_consume(fftw_complex* modes, AccReal* field) const
{
    if (layout_ != Layout::half_complex || !plan_aligned(field) || !plan_aligned(modes))
    {
        throw std::invalid_argument("PrunedFFT3D::c2r_consume: aligned "
                                    "half-complex arrays required");
    }
    fftw_execute_dft(backward_[2].get(), modes, modes);
    fftw_execute_dft(backward_[1].get(), modes, modes);
    fftw_execute_dft_c2r(backward_[0].get(), modes, field);
}

} // namespace ATV::cpu::pw::internal
