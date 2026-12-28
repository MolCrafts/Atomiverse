/// @file src/cpu/observe/classical_polarization.cpp
/// @brief Classical polarization density from Frame charges.

#include "atomiverse/cpu/observe/classical_polarization.h"

#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV {
namespace cpu {
namespace md {

void ClassicalPolarization::launch(const cpu::LaunchContext& ctx) {
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    const double V = f.box.volume();
    if (!(V > 0.0)) {
        throw std::runtime_error(
            "ClassicalPolarization: box volume must be positive");
    }

    const StorageReal* __restrict q = std::as_const(f).span(kAtom_charge);
    const StorageReal* __restrict x = f.span(kAtom_x);
    const StorageReal* __restrict y = f.span(kAtom_y);
    const StorageReal* __restrict z = f.span(kAtom_z);
    const auto image = std::as_const(f).span(kAtom_image);

    double mx = 0.0, my = 0.0, mz = 0.0;
#pragma omp parallel for reduction(+ : mx, my, mz) schedule(static)
    for (int i = 0; i < n; ++i) {
        const double qi = static_cast<double>(q[i]);
        const auto shift = f.box.to_cartesian(
            {double(image(i, 0)), double(image(i, 1)), double(image(i, 2))});
        mx += qi * (x[i] + shift[0]);
        my += qi * (y[i] + shift[1]);
        mz += qi * (z[i] + shift[2]);
    }

#ifdef ATV_HAS_MPI
    if (ctx.runtime.md.dd && ctx.runtime.mpi_size > 1
        && ctx.runtime.md.dd->cart_comm != MPI_COMM_NULL) {
        double moments[3] = {mx, my, mz};
        MPI_Allreduce(MPI_IN_PLACE, moments, 3, MPI_DOUBLE, MPI_SUM,
                      ctx.runtime.md.dd->cart_comm);
        mx = moments[0];
        my = moments[1];
        mz = moments[2];
    }
#endif
    mu_ = {mx, my, mz};
    P_ = {mx / V, my / V, mz / V};
}

} // namespace md
} // namespace cpu
} // namespace ATV
