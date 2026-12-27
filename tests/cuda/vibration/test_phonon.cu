#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/vibration/internal/phonon.h"
#include <gtest/gtest.h>

TEST(Phonon, DispersionMatchesCpuForTiedImagesAndImaginaryModes) {
    using namespace ATV;
    cpu::Frame unit(1);
    unit.box = cpu::Box::cubic(4);
    unit.span(kAtom_atomic_number)[0] = 6;
    unit.span(kAtom_x)[0] = unit.span(kAtom_y)[0] = unit.span(kAtom_z)[0] = 0;
    cpu::vib::PhononResult r;
    r.na = r.n_atoms = 2;
    r.n_unit = 1;
    r.hessian = xt::zeros<double>({6, 6});
    for (int d = 0; d < 3; ++d) {
        double k = d == 0 ? -1. : d;
        r.hessian(d, d) = r.hessian(d + 3, d + 3) = 2 * k;
        r.hessian(d, d + 3) = r.hessian(d + 3, d) = -2 * k;
    }
    cpu::vib::PhononDispersion path;
    path.qfrac = {{0.125, 0, 0}, {0.25, 0, 0}, {0.5, 0, 0}};
    auto cpu_result = path.compute(r.hessian, unit, 2, 1, 1);
    auto gpu = ATV::cuda::vib::internal::dispersion(path, r, unit);
    ASSERT_EQ(gpu.qfrac, path.qfrac);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double expected = cpu_result.frequencies_cm[i][j];
            EXPECT_NEAR(gpu.frequencies_cm[i][j], expected,
                        1e-9 * std::abs(expected));
        }
}
