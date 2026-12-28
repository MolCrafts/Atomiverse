/// @file src/cuda/semiempirical/result_units.cuh
/// @brief Run units of the last results kept on a CUDA semiempirical method.
#pragma once

#include "../../cpu/semiempirical/result_units.h"
#include "atomiverse/core/physical_units.h"
#include "atomiverse/cuda/component/context.cuh"

namespace ATV::cuda::semiempirical::internal {

using cpu::semiempirical::internal::energy_per_ev;

/// Run energy units per eV. A nested method sees electronic units in its
/// Context and finds those of the run in `inherited_units`.
inline double energy_per_ev(const Context& ctx) {
    const auto& run =
        ctx.exec.inherited_units ? *ctx.exec.inherited_units : ctx.units;
    return units::convert(
        1., units::PhysicalUnits::from_style("electronic").energy(),
        run.physical().energy());
}

} // namespace ATV::cuda::semiempirical::internal
