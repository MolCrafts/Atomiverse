/// @file cpu/gpw/internal/nonlocal_convolution.h
/// @brief Convolution of the nonlocal correlation functionals (Román-Pérez and
///        Soler, Phys. Rev. Lett. 103, 096102 (2009)).
///
/// The functional is ½ Σ_ab ∫∫ θ_a(r) φ_ab(|r−r'|) θ_b(r') with N functions
/// θ_a(r) of the density. In reciprocal space the double integral is one
/// product per plane wave.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

#include <fftw3.h>

#include "atomiverse/cpu/device/chunked_range.h"
#include "atomiverse/cpu/device/fft_buffer.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/fft_cache.h"

namespace ATV::cpu::gpw::internal
{

/// @brief Soft limit q0 = q_cut (1 − exp(−Σ_m (q/q_cut)^m / m)), m = 1 … 12.
struct SaturatedQ
{
    double value;      ///< q0.
    double derivative; ///< dq0/dq.
};

inline SaturatedQ saturate(double q, double q_cut)
{
    const double x = q / q_cut;
    double exponent = 0.0;
    double slope = 0.0;
    double power = 1.0;
    for (int m = 1; m <= 12; ++m)
    {
        power *= x;
        exponent += power / static_cast<double>(m);
        slope += std::pow(x, m - 1);
    }
    const double rest = std::exp(-exponent);
    return {q_cut * (1.0 - rest), rest * slope};
}

/// @brief Linear interpolation in a kernel table of N × N values per |k|.
/// @param table Values for |k| = 0, step, 2 step, …
/// @param count Number of |k| values.
/// @param step Spacing of the table [Bohr⁻¹].
/// @param k Wave vector [Bohr⁻¹], ≥ 0.
/// @param phi Receives N × N values, zero beyond the table.
template <int N>
void interpolate_kernel(const float* table, int count, double step, double k, double* phi)
{
    constexpr int kSize = N * N;
    const double x = k / step;
    const int left = static_cast<int>(std::floor(x));
    if (left > count - 2)
    {
        std::fill_n(phi, kSize, 0.0);
        return;
    }
    const double t = x - static_cast<double>(left);
    const float* lower = table + static_cast<std::ptrdiff_t>(left) * kSize;
    const float* upper = lower + kSize;
    for (int i = 0; i < kSize; ++i)
        phi[i] = static_cast<double>(lower[i]) * (1.0 - t) + static_cast<double>(upper[i]) * t;
}

/// @brief The functions θ_a on the grid and their convolution.
/// @tparam N Number of functions.
template <int N>
class NonlocalConvolution
{
  public:
    /// @param grid Density grid, which must outlive the object.
    explicit NonlocalConvolution(const UniformGrid& grid)
        : grid_(grid), npts_(grid.npts()), nz_(grid.n[2] / 2 + 1),
          waves_(static_cast<std::ptrdiff_t>(grid.n[0]) * grid.n[1] * nz_), real_(static_cast<std::size_t>(npts_) * N),
          reciprocal_(static_cast<std::size_t>(waves_) * N)
    {
    }

    /// @brief Values of function @p a on the grid.
    [[nodiscard]] double* function(int a) { return real_.data() + a * npts_; }

    /// @brief Fourier transform of every θ_a.
    void transform()
    {
        for (int a = 0; a < N; ++a)
            fft_().execute_r2c(function(a), wave_(a));
    }

    /// @brief Σ_k Σ_ab θ_a*(k) φ_ab(k) θ_b(k) over all plane waves.
    /// @param kernel Called as kernel(k, phi) from parallel threads.
    /// @param potential Whether to replace θ_a by u_a = Σ_b φ_ab θ_b.
    /// @return The sum, with unnormalized transforms.
    template <class Kernel>
    double convolve(const Kernel& kernel, bool potential)
    {
        const device::ChunkedRange chunks(waves_, 64);
        std::vector<double> partial(chunks.chunks(), 0.0);
#pragma omp parallel for schedule(dynamic, 1)
        for (long chunk = 0; chunk < chunks.chunks(); ++chunk)
        {
            double sum = 0.0;
            for (long wave = chunks.begin(chunk); wave < chunks.end(chunk); ++wave)
                sum += convolve_wave_(wave, kernel, potential);
            partial[chunk] = sum;
        }
        double sum = 0.0;
        for (const double value : partial)
            sum += value;
        return sum;
    }

    /// @brief Transform the u_a back to the grid, into `function(a)`.
    void transform_back()
    {
        const double scale = 1.0 / static_cast<double>(npts_);
        for (int a = 0; a < N; ++a)
        {
            fft_().execute_c2r(wave_(a), function(a));
            double* values = function(a);
            for (long g = 0; g < npts_; ++g)
                values[g] *= scale;
        }
    }

  private:
    [[nodiscard]] R2cFft& fft_() const { return R2cFft::for_shape(grid_.n[0], grid_.n[1], grid_.n[2]); }
    [[nodiscard]] fftw_complex* wave_(int a) { return reciprocal_.data() + a * waves_; }

    template <class Kernel>
    double convolve_wave_(long wave, const Kernel& kernel, bool potential)
    {
        const long plane = static_cast<long>(grid_.n[1]) * nz_;
        const long index[3] = {wave / plane, wave / nz_ % grid_.n[1], wave % nz_};
        double g[3];
        for (int d = 0; d < 3; ++d)
        {
            const long m = d < 2 && index[d] > grid_.n[d] / 2 ? index[d] - grid_.n[d] : index[d];
            g[d] = static_cast<double>(m) * (2.0 * std::numbers::pi / grid_.L[d]);
        }
        // The half spectrum holds one of each pair ±k.
        const bool own_pair = index[2] == 0 || (grid_.n[2] % 2 == 0 && index[2] == nz_ - 1);
        const double weight = own_pair ? 1.0 : 2.0;

        std::array<double, static_cast<std::size_t>(N) * N> phi; // NOLINT(*-member-init): filled below, hot path
        std::array<std::complex<double>, N> theta;
        kernel(std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), phi.data());
        for (int a = 0; a < N; ++a)
        {
            const fftw_complex& value = wave_(a)[wave];
            theta[a] = {value[0], value[1]};
        }
        double sum = 0.0;
        for (int a = 0; a < N; ++a)
        {
            std::complex<double> u(0.0, 0.0);
            for (int b = 0; b < N; ++b)
                u += theta[b] * phi[a * N + b];
            sum += weight * (theta[a].real() * u.real() + theta[a].imag() * u.imag());
            if (potential)
            {
                fftw_complex& value = wave_(a)[wave];
                value[0] = u.real();
                value[1] = u.imag();
            }
        }
        return sum;
    }

    const UniformGrid& grid_;
    long npts_;
    int nz_;     ///< Points of the half spectrum along z.
    long waves_; ///< Plane waves of the half spectrum.
    device::FftBuffer<double> real_;
    device::FftBuffer<fftw_complex> reciprocal_;
};

} // namespace ATV::cpu::gpw::internal
