/// @file tests/cuda/record/test_pressure_series.cu
/// @brief Unit tests of `cuda::md::PressureSeries`
///        (cuda/record/pressure_series.cuh): each row is the −P* of the
///        state after its step, compared with the CPU oracle's pair virial
///        and lab-frame kinetic tensor through the shared row formula; see
///        step_convention_helpers.h.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/record/pressure_series.h"
#include "atomiverse/cuda/record/pressure_series.cuh"
#include "cuda/precision_helpers.h"

#include "cuda/record/step_convention_helpers.h"

using namespace ATV;
using namespace atv_test::record;

namespace {
cpu::Frame pressure_input() {
    cpu::Frame f = make_frame();
    // Tilt both lattice directions to give the shear virials a resolved signal.
    for (int i = 0; i < kN; ++i) {
        f.span(kAtom_y)[i] += 0.2 * (i % 5);
        f.span(kAtom_z)[i] += 0.3 * (i % 5) + 0.4 * (i / 5);
        f.span(kAtom_vx)[i] += 0.01 * (i % 5);
    }
    return f;
}
} // namespace

// A fresh 6-step run at every 2 writes rows for steps 0, 2, 4, 6, each the
// −P* of the state after that many steps: the CPU oracle's pair virial and
// lab-frame kinetic tensor through the shared row formula.
TEST(PressureSeries, ConsumeWritesStateAfterEachRowStep) {
    const std::string path = fresh_tmp("atv_cuda_pressure_series.dat");
    {
        cpu::Frame frame = pressure_input();
        cuda::md::MD sim;
        mount_cuda_lj(sim);
        sim.on(md::Phase::end_of_step)
            .add(cuda::md::PressureSeries{path, 2, kEps, 0}, +20);
        sim.build();
        sim.run(frame, 6);
    }
    const auto rows = read_rows(path);
    ASSERT_EQ(rows.size(), 4u);
    // LJ powers amplify coordinate subtraction by ~12*box/r per step, over six
    // steps.
    const double tol =
        atv_test::tolerance<cuda::force_t>(1e-6, 12 * kBox / kSigma * 6);
    double previous = 0.0;
    for (std::size_t f = 0; f < rows.size(); ++f) {
        const auto& r = rows[f];
        ASSERT_EQ(r.size(), 14u);
        const long long step = static_cast<long long>(r[0]);
        SCOPED_TRACE("row " + std::to_string(f) + " step "
                     + std::to_string(step));
        EXPECT_EQ(step, static_cast<long long>(2 * f));
        const cpu::Frame ref =
            cpu_state_after(pressure_input(), static_cast<int>(step));
        double stress[6], kinetic[6] = {};
        for (int a = 0; a < 6; ++a)
            stress[a] = ref.meta.get(kStress)[a];
        for (int i = 0; i < kN; ++i) {
            const double m = ref.span(kAtom_mass)[i]
                             * units::UnitSystem::lj().kinetic_energy.scale();
            const double v[3] = {ref.span(kAtom_vx)[i], ref.span(kAtom_vy)[i],
                                 ref.span(kAtom_vz)[i]};
            kinetic[0] += m * v[0] * v[0];
            kinetic[1] += m * v[1] * v[1];
            kinetic[2] += m * v[2] * v[2];
            kinetic[3] += m * v[0] * v[1];
            kinetic[4] += m * v[0] * v[2];
            kinetic[5] += m * v[1] * v[2];
        }
        double cell[9] = {};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                cell[3 * a + b] = ref.box.cell()(a, b);
        cpu::PressureSeriesRow want;
        std::string error;
        ASSERT_TRUE(cpu::pressure_series_row(stress, kinetic, cell, cell, 0,
                                             kEps, step, want, error))
            << error;
        EXPECT_NEAR(r[1], 0.0, 1e-12) << "no deformation: strain stays 0";
        for (int c = 0; c < 6; ++c)
            EXPECT_NEAR(r[2 + c], want.minus_p_star[c],
                        tol * std::abs(want.minus_p_star[c]) + 1e-12)
                << "-P* component " << c;
        if (f > 0)
            EXPECT_GT(std::abs(want.minus_p_star[0] - previous),
                      10 * tol * std::abs(previous))
                << "the oracle must separate the sampled steps";
        previous = want.minus_p_star[0];
    }
    remove_file(path);
}
