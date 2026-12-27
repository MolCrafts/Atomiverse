#pragma once
#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"
#include "atomiverse/cpu/vibration/phonon_result.h"

namespace ATV::cuda::vib::internal {
cpu::vib::PhononResult finite_displacements(const cpu::Frame& unit, int na,
                                            int nb, int nc, double step,
                                            bool richardson,
                                            potentials::LJKernel lj,
                                            double cutoff, double skin);
cpu::vib::PhononDispersionResult
dispersion(const cpu::vib::PhononDispersion& path,
           const cpu::vib::PhononResult& result, const cpu::Frame& unit);
} // namespace ATV::cuda::vib::internal
