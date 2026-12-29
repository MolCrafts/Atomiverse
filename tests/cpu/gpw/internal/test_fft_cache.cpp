/// @file tests/cpu/gpw/internal/test_fft_cache.cpp
/// @brief Unit tests of cpu/gpw/internal/fft_cache.h: the cached real-to-complex
///        FFT plan `R2cFft` (its inverse transform and the safety of its work
///        buffers under FFTW MEASURE planning).

#include <algorithm>
#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/internal/fft_cache.h"

using ATV::cpu::device::FftBuffer;
using ATV::cpu::gpw::R2cFft;

// Analytic inverse transform, without a forward-transform twin. The first c2r
// call must not let MEASURE planning destroy live primary/alternate arrays.
TEST(R2cFft, ExecuteC2rPreservesLiveBuffersAndMatchesAnalyticMode)
{
    const int shapes[3][3] = {{5, 7, 8}, {7, 5, 8}, {5, 8, 7}};
    for (int path = 0; path < 3; ++path)
    {
        SCOPED_TRACE(path); // primary, alternate, caller-owned
        const auto& shape = shapes[path];
        auto& fft = R2cFft::for_shape(shape[0], shape[1], shape[2]);
        const long nr = fft.ntot();
        const long nc = fft.ncplx();
        auto fill_complex = [nc](fftw_complex* data, double re, double im) {
            for (long i = 0; i < nc; ++i)
            {
                data[i][0] = re;
                data[i][1] = im;
            }
        };
        auto expect_real = [nr](const double* data, double value) {
            double error = 0;
            for (long i = 0; i < nr; ++i)
            {
                ASSERT_TRUE(std::isfinite(data[i]));
                error = std::max(error, std::abs(data[i] - value));
            }
            EXPECT_DOUBLE_EQ(error, 0);
        };
        auto expect_complex = [nc](const fftw_complex* data, double re, double im) {
            double error = 0;
            for (long i = 0; i < nc; ++i)
            {
                ASSERT_TRUE(std::isfinite(data[i][0]));
                ASSERT_TRUE(std::isfinite(data[i][1]));
                error = std::max(error, std::abs(data[i][0] - re));
                error = std::max(error, std::abs(data[i][1] - im));
            }
            EXPECT_DOUBLE_EQ(error, 0);
        };
        std::fill_n(fft.r(), nr, 13.0);
        fill_complex(fft.c(), 17.0, -19.0);
        std::fill_n(fft.r2(), nr, 23.0);
        fill_complex(fft.c2(), 29.0, -31.0);
        FftBuffer<double> external_r(static_cast<std::size_t>(nr));
        FftBuffer<fftw_complex> external_c(static_cast<std::size_t>(nc));
        double* output = path == 0 ? fft.r() : path == 1 ? fft.r2() : external_r.data();
        fftw_complex* input = path == 0 ? fft.c() : path == 1 ? fft.c2() : external_c.data();
        fill_complex(input, 0, 0);
        // f(x,y,z)=2+cos(2*pi*x/n0)+0.5*sin(2*pi*z/n2).
        // FFTW is unnormalized; these are its exact DFT coefficients.
        input[0][0] = 2.0 * nr;
        input[static_cast<std::ptrdiff_t>(shape[1]) * fft.n2c()][0] = 0.5 * nr;
        input[static_cast<std::ptrdiff_t>(shape[0] - 1) * shape[1] * fft.n2c()][0] = 0.5 * nr;
        input[1][1] = -0.25 * nr;
        if (path == 0)
        {
            fft.execute_c2r();
        }
        else if (path == 1)
        {
            fft.execute_c2r_alt();
        }
        else
        {
            fft.execute_c2r(input, output);
        }

        double error = 0;
        for (int x = 0; x < shape[0]; ++x)
        {
            for (int y = 0; y < shape[1]; ++y)
            {
                for (int z = 0; z < shape[2]; ++z)
                {
                    const long i = (x * shape[1] + y) * shape[2] + z;
                    ASSERT_TRUE(std::isfinite(output[i]));
                    const double exact =
                        2 + std::cos(2 * M_PI * x / shape[0]) + 0.5 * std::sin(2 * M_PI * z / shape[2]);
                    error = std::max(error, std::abs(output[i] / nr - exact));
                }
            }
        }
        EXPECT_LT(error, 1e-12);
        // c2r itself may destroy its input; unrelated work arrays must survive.
        if (path != 0)
        {
            expect_real(fft.r(), 13.0);
            expect_complex(fft.c(), 17.0, -19.0);
        }
        if (path != 1)
        {
            expect_real(fft.r2(), 23.0);
            expect_complex(fft.c2(), 29.0, -31.0);
        }
    }
}
