/// @file
/// @brief C5H7 doublet geometry in angstrom for LSDA spectra and forces.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_perf
{
inline ATV::cpu::Frame pentadienyl()
{
    constexpr double xyz[][3] = {{0, 0, 0},        {1.2, 0.7, 0.01},   {2.42, -0.01, -0.02}, {3.62, 0.69, 0},
                                 {4.83, 0, 0.01},  {-0.95, 0.54, 0},   {0.01, -1.08, 0},     {1.2, 1.78, 0.03},
                                 {2.42, -1.09, 0}, {3.62, 1.77, 0.01}, {5.77, 0.54, 0},      {4.82, -1.08, 0.02}};
    ATV::cpu::Frame frame(12);
    for (int i = 0; i < 12; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = i < 5 ? 6 : 1;
        frame.span(ATV::kAtom_mass)[i] = i < 5 ? 12. : 1.;
        frame.span(ATV::kAtom_x)[i] = xyz[i][0];
        frame.span(ATV::kAtom_y)[i] = xyz[i][1];
        frame.span(ATV::kAtom_z)[i] = xyz[i][2];
    }
    frame.box = ATV::cpu::Box::cubic(20.);
    return frame;
}
} // namespace atv_perf
