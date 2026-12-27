#include "atomiverse/cpu/planewave/internal/veff_builder.h"
#include <cmath>
#include <gtest/gtest.h>

using namespace ATV::cpu::pw::internal;

TEST(VeffBuilder, StepProjectsSuccessiveSpinPotentialsOntoBandGrid) {
    using Complex = std::complex<ATV::AccReal>;
    PWWorkspace density, bands;
    GVectorList modes;
    modes.h = {0, 3, -3};
    modes.k = modes.l = {0, 0, 0};
    density.gvec = &modes;
    density.n_g = 3;
    density.nr = 16 * 8 * 8;
    density.nc = 9 * 8 * 8;
    const std::array<Complex, 3> local{.25, 0., 0.};
    density.V_loc_G = local;
    density.V_H_G = xt::xarray<Complex>{0., .125, .125};
    density.V_eff_G = density.V_H_G;
    bands.fft_nx = 8;
    bands.fft_ny = bands.fft_nz = 4;
    bands.fft = std::make_unique<FFTPlan3D>(8, 4, 4);
    bands.nr = bands.fft->nr();
    bands.nc = bands.fft->nc();
    VeffBuilder builder;
    builder.prepare(density);
    for (double spin : {1., -1.}) {
        density.V_xc_G =
            xt::xarray<Complex>{0., Complex(0, spin), Complex(0, -spin)};
        builder.step(density, &bands);
        ASSERT_EQ(bands.V_eff_r.size(), bands.nr);
        for (int i = 0; i < bands.nr; ++i) {
            const double phase = 6 * std::acos(-1.) * (i % 8) / 8;
            EXPECT_NEAR(bands.V_eff_r[i],
                        .25 + .25 * std::cos(phase)
                            - 2 * spin * std::sin(phase),
                        1e-13);
        }
    }
}
