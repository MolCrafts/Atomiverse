/// @file benchmarks/perf/scf/cam_cuda.cu
/// @brief Time semilocal CAM on a resident CUDA spin grid.
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/xc/xc_cam.cuh"
#include "cam_grid.h"

namespace {
using namespace atv_perf;
ATV_PERF_CASE(s, {"scf.cam",
                  Backend::cuda,
                  Scope::kernel,
                  "CAM-B3LYP scalar energy and five derivatives",
                  {"polarized"},
                  0.03,
                  1e-4}) {
    const cam::Grid grid(s.size(65536));
    const size_t n = grid.n;
    thrust::device_vector<double> values(grid.data.begin(), grid.data.end());
    values.resize(11 * n);
    auto channel = [&](int k) {
        return std::span<double>(
            thrust::raw_pointer_cast(values.data()) + k * n, n);
    };
    const ATV::electronic::XcBatch in{ATV::electronic::XcSpin::Collinear,
                                      channel(0),
                                      channel(1),
                                      channel(2),
                                      channel(3),
                                      channel(4)};
    const ATV::electronic::XcOutput out{channel(5), channel(6), channel(7),
                                        channel(8), channel(9), channel(10)};
    auto evaluate = [&] { ATV::cuda::xc::xc_cam_grid(in, out); };
    s.warmup(evaluate);
    s.measure(n, "point", evaluate);
    grid.check(s, values[7 * n], values[6 * n + 1], values[10 * n + 2]);
}
} // namespace
